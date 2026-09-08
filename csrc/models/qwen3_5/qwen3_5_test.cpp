/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <algorithm>
#include <cstring>

#include "cache_manager/cache_layout/gdn_block_layout.h"
#include "models/base/fake_weight_for_test.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "models/qwen3_5/qwen3_5_config.h"
#include "models/qwen3_5/qwen3_5_model.h"
#include "models/qwen3_5/qwen3_5_test_helper.h"
#include "models/qwen3_5/qwen3_5_weight_loader.h"

#ifdef ENABLE_CUDA
#  include <cuda_runtime.h>
#  include <torch/torch.h>
#endif

using namespace ksana_llm;

// --- state slot 池（自管模式：CompressorSlotResource + slot 0 哨兵偏移） -----

// GDN 用 slot_resource 分配 [0, capacity) 的 slot，meta_builder 传给 kernel 时 +1
// 跳过 slot 0（NULL 哨兵）。校验分配/回收语义与 slot 落在合法区间内。
TEST(Qwen3_5GdnStateSlotTest, SlotResourceLifecycle) {
  RuntimeConfig runtime_config;
  runtime_config.max_batch_size = 4;
  runtime_config.max_pp_batch_num = 1;

  CompressorSlotResource slot_resource;
  slot_resource.Init(runtime_config);

  // 池容量 = max_batch_size * max_pp_batch_num = 4，与模型侧 state buffer 同口径。
  // Layout 纯几何（KDAStateLayout 模式，Initialize 从 config 现算）；几何经
  // Qwen3_5Config::gdn_config 持有并绑到 BaseModelConfig::gdn（与 parser 同构）。
  auto layout_model_config = std::make_shared<Qwen3_5Config>();
  layout_model_config->num_layer = 2;
  layout_model_config->gdn_config.num_key_heads = 2;
  layout_model_config->gdn_config.num_value_heads = 2;
  layout_model_config->gdn_config.head_k_dim = 4;
  layout_model_config->gdn_config.head_v_dim = 4;
  layout_model_config->gdn_config.conv_kernel_dim = 4;
  layout_model_config->gdn = &layout_model_config->gdn_config;
  GdnBlockLayout pool;
  PipelineConfig layout_pipeline_config;
  layout_pipeline_config.lower_layer_idx = 0;
  layout_pipeline_config.upper_layer_idx = 1;
  pool.Initialize(*layout_model_config, layout_pipeline_config, runtime_config);
  const int64_t usable = static_cast<int64_t>(pool.GetNumSlots()) - 1;  // 4

  // 分配后 slot + 1 落在 [1, usable]（slot 0 保留给 NULL）。
  for (int64_t req_id = 100; req_id < 104; ++req_id) {
    slot_resource.Alloc(req_id);
    EXPECT_TRUE(slot_resource.Has(req_id));
    const int32_t kernel_slot = static_cast<int32_t>(slot_resource.Get(req_id)) + 1;
    EXPECT_GE(kernel_slot, 1);
    EXPECT_LE(kernel_slot, usable);
  }

  // 同 req 重复 Alloc 幂等（不消耗新 slot）。
  const int prev = slot_resource.Get(100);
  slot_resource.Alloc(100);
  EXPECT_EQ(slot_resource.Get(100), prev);

  // Free 后释放，可被新请求复用（池容量恒定，不泄漏）。
  slot_resource.Free(100);
  EXPECT_FALSE(slot_resource.Has(100));
  slot_resource.Alloc(200);
  EXPECT_TRUE(slot_resource.Has(200));
  const int32_t reused = static_cast<int32_t>(slot_resource.Get(200)) + 1;
  EXPECT_GE(reused, 1);
  EXPECT_LE(reused, usable);
}

class Qwen3_5DenseTest : public Qwen3_5TestBase {};

// Qwen3.5 dense forward. Always runs against the real /model/Qwen3.5-4B
// checkpoint (available on every CI GPU node); skips when it is absent.
TEST_F(Qwen3_5DenseTest, ForwardTest) {
#ifdef ENABLE_CUDA
  // yaml 启用 mtp_step_num=1：同时覆盖 nextn 层构建、draft model 与 spec 元数据路径。
  // 4B 几何：H_key=16, HV=32, D=8192。
  if (!EnsureGdnCubinsForTest(16, 32, 8192)) {
    GTEST_SKIP() << "GDN cubin ensure failed (triton not available); skipping.";
  }
  RunRealForward<Qwen3_5Model>("/model/Qwen3.5-4B", WriteTestYaml("/model/Qwen3.5-4B"),
                               /*assert_mtp=*/true);
#else
  GTEST_SKIP() << "CUDA is disabled.";
#endif
}

// Covers block-FP8 FA q/gate deinterleave, QKV/scale concat and scale binding.
// This loader-only path requires CUDA but no FP8 tensor-core support.
#ifdef ENABLE_CUDA
class Qwen3_5DenseFp8LoaderTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    const auto& env = Singleton<Environment>::GetInstance();

    context_ = std::make_shared<Context>();
    context_->global.reset(new GlobalContext(1, 1, 1, env));
    context_->global->InitDistributedConfig();
    ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
    context_->device = std::make_shared<DeviceContext>(1);
    context_->device->ext->InitNcclParam(nccl_uid);

    env_ = env;
    env_->SetTensorParallelSize(1);
    PipelineConfig pc;
    pc.lower_layer_idx = 0;
    pc.upper_layer_idx = 0;
    env_->SetPipelineConfig(pc);

    auto cfg = std::make_shared<Qwen3_5Config>();
    cfg->num_layer = 1;
    cfg->hidden_units = kHidden;
    cfg->size_per_head = kHeadDim;
    cfg->head_num = kNumHeads;
    cfg->num_key_value_heads = kKvHeads;
    cfg->weight_data_type = DataType::TYPE_BF16;
    cfg->quant = &cfg->quant_config;
    cfg->quant_config.method = QUANT_BLOCK_FP8_E4M3;
    cfg->quant_config.is_fp8_blockwise = true;
    cfg->quant_config.weight_block_size = {kBlock, kBlock};
    model_config_ = cfg;

    loader_ = std::make_shared<Qwen3_5WeightLoader>(model_config_, env_, context_);
  }

  void TearDown() override {
    device_weights_.clear();
    DeviceSynchronize();
  }

  // q_proj stores [q | gate] per head; sentinels verify the final ordering.
  void AddFaHostWeights(std::unordered_map<std::string, Tensor>& host) {
    const std::string p = "model.layers.0.self_attn.";
    const size_t q_rows = 2 * kHeadDim * kNumHeads;  // q + gate interleaved
    const size_t kv_rows = kHeadDim * kKvHeads;
    host[p + "q_proj.weight"] = Tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP8_E4M3, {q_rows, kHidden});
    host[p + "q_proj.weight_scale_inv"] =
        Tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_BF16, {q_rows / kBlock, kHidden / kBlock});
    for (const char* proj : {"k_proj", "v_proj"}) {
      host[p + proj + ".weight"] = Tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP8_E4M3, {kv_rows, kHidden});
      host[p + proj + ".weight_scale_inv"] =
          Tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_BF16, {kv_rows / kBlock, kHidden / kBlock});
    }

    auto* q = host[p + "q_proj.weight"].GetPtr<uint8_t>();
    for (size_t head = 0; head < kNumHeads; ++head) {
      std::memset(q + head * 2 * kHeadDim * kHidden, 0x11 + head * 0x10, kHeadDim * kHidden);
      std::memset(q + (head * 2 + 1) * kHeadDim * kHidden, 0x12 + head * 0x10, kHeadDim * kHidden);
    }
    std::memset(host[p + "k_proj.weight"].GetPtr<void>(), 0x31, kv_rows * kHidden);
    std::memset(host[p + "v_proj.weight"].GetPtr<void>(), 0x41, kv_rows * kHidden);

    auto* q_scale = host[p + "q_proj.weight_scale_inv"].GetPtr<bfloat16>();
    const size_t scale_cols = kHidden / kBlock;
    for (size_t row = 0; row < q_rows / kBlock; ++row) {
      std::fill_n(q_scale + row * scale_cols, scale_cols, bfloat16(static_cast<float>(row + 1)));
    }
    std::fill_n(host[p + "k_proj.weight_scale_inv"].GetPtr<bfloat16>(), scale_cols, bfloat16(5.0f));
    std::fill_n(host[p + "v_proj.weight_scale_inv"].GetPtr<bfloat16>(), scale_cols, bfloat16(6.0f));
  }

  template <typename T>
  static T ReadDevice(const Tensor& tensor, size_t offset) {
    T value{};
    Memcpy(&value, tensor.GetPtr<T>() + offset, sizeof(T), MEMCPY_DEVICE_TO_HOST);
    DeviceSynchronize();
    return value;
  }

  static constexpr size_t kHeadDim = 128;
  static constexpr size_t kNumHeads = 2;
  static constexpr size_t kKvHeads = 1;
  static constexpr size_t kHidden = 256;
  static constexpr size_t kBlock = 128;

  std::shared_ptr<Context> context_{nullptr};
  std::shared_ptr<Environment> env_{nullptr};
  std::shared_ptr<BaseModelConfig> model_config_{nullptr};
  std::shared_ptr<Qwen3_5WeightLoader> loader_{nullptr};
  std::unordered_map<std::string, Tensor> device_weights_;
};

TEST_F(Qwen3_5DenseFp8LoaderTest, MissingFp8ScaleFails) {
  std::unordered_map<std::string, Tensor> weights;
  weights["model.layers.0.linear_attn.in_proj_qkv.weight"].dtype = DataType::TYPE_FP8_E4M3;

  Status status = loader_->BindFp8WeightScales(weights);
  EXPECT_FALSE(status.OK());
  EXPECT_EQ(status.GetCode(), RET_MODEL_LOAD_FAILED);
}

TEST_F(Qwen3_5DenseFp8LoaderTest, BindsFp32Scale) {
  std::unordered_map<std::string, Tensor> weights;
  const std::string weight_name = "model.layers.0.linear_attn.in_proj_qkv.weight";
  weights[weight_name].dtype = DataType::TYPE_FP8_E4M3;
  weights[weight_name + "_scale_inv"].dtype = DataType::TYPE_FP32;
  auto& weight = weights.at(weight_name);
  auto& scale = weights.at(weight_name + "_scale_inv");

  EXPECT_TRUE(loader_->BindFp8WeightScales(weights).OK());
  EXPECT_EQ(weight.weight_scales, &scale);
}

TEST_F(Qwen3_5DenseFp8LoaderTest, PostProcessFaLayerFp8) {
  std::unordered_map<std::string, Tensor> host_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;
  AddFaHostWeights(host_weights);

  ASSERT_TRUE(loader_->ProcessModelWeights(host_weights, 0, device_weights_, left_host_weights).OK());
  ASSERT_TRUE(loader_->PostProcessModelWeights(device_weights_, 0).OK());

  const std::string p = "model.layers.0.self_attn.";
  const size_t q_dim = kHeadDim * kNumHeads;                // 256
  const size_t qkv_rows = q_dim + 2 * kHeadDim * kKvHeads;  // 256 + 128 + 128 = 512

  const std::string qkv_name = p + "query_key_value.weight";
  const std::string gate_name = p + "attn_gate.weight";
  const Tensor& qkv_weight = device_weights_.at(qkv_name);
  const Tensor& gate_weight = device_weights_.at(gate_name);
  const Tensor& qkv_scale = device_weights_.at(qkv_name + "_scale_inv");
  const Tensor& gate_scale = device_weights_.at(gate_name + "_scale_inv");
  const size_t scale_cols = kHidden / kBlock;

  EXPECT_EQ(qkv_weight.dtype, DataType::TYPE_FP8_E4M3);
  ASSERT_EQ(qkv_weight.shape, (std::vector<size_t>{qkv_rows, kHidden}));
  EXPECT_EQ(qkv_weight.weight_scales, &qkv_scale);
  EXPECT_EQ(gate_weight.dtype, DataType::TYPE_FP8_E4M3);
  ASSERT_EQ(gate_weight.shape, (std::vector<size_t>{q_dim, kHidden}));
  EXPECT_EQ(gate_weight.weight_scales, &gate_scale);
  EXPECT_EQ(qkv_scale.dtype, DataType::TYPE_FP32);
  ASSERT_EQ(qkv_scale.shape, (std::vector<size_t>{qkv_rows / kBlock, scale_cols}));
  ASSERT_EQ(gate_scale.shape, (std::vector<size_t>{q_dim / kBlock, scale_cols}));

  EXPECT_EQ(ReadDevice<uint8_t>(qkv_weight, 0), 0x11);
  EXPECT_EQ(ReadDevice<uint8_t>(qkv_weight, kHeadDim * kHidden), 0x21);
  EXPECT_EQ(ReadDevice<uint8_t>(qkv_weight, q_dim * kHidden), 0x31);
  EXPECT_EQ(ReadDevice<uint8_t>(qkv_weight, (q_dim + kHeadDim * kKvHeads) * kHidden), 0x41);
  EXPECT_EQ(ReadDevice<uint8_t>(gate_weight, 0), 0x12);
  EXPECT_EQ(ReadDevice<uint8_t>(gate_weight, kHeadDim * kHidden), 0x22);
  EXPECT_FLOAT_EQ(ReadDevice<float>(qkv_scale, 0), 1.0f);
  EXPECT_FLOAT_EQ(ReadDevice<float>(qkv_scale, scale_cols), 3.0f);
  EXPECT_FLOAT_EQ(ReadDevice<float>(qkv_scale, 2 * scale_cols), 5.0f);
  EXPECT_FLOAT_EQ(ReadDevice<float>(qkv_scale, 3 * scale_cols), 6.0f);
  EXPECT_FLOAT_EQ(ReadDevice<float>(gate_scale, 0), 2.0f);
  EXPECT_FLOAT_EQ(ReadDevice<float>(gate_scale, scale_cols), 4.0f);

  for (const char* proj : {"q_proj", "k_proj", "v_proj"}) {
    EXPECT_EQ(device_weights_.find(p + proj + ".weight"), device_weights_.end());
    EXPECT_EQ(device_weights_.find(p + proj + ".weight_scale_inv"), device_weights_.end());
  }
}

class FakeQwen3_5DenseFp8Weight : public FakeSimpleWeight {
 public:
  FakeQwen3_5DenseFp8Weight(const BaseModelConfig& model_config, const RuntimeConfig& runtime_config, int rank)
      : FakeSimpleWeight(model_config, runtime_config, rank, false, false, false) {
    OverwriteFp8(model_config);
  }

 private:
  void MakeFp8(const std::string& name, const std::vector<size_t>& shape) {
    const auto device = torch::Device(torch::kCUDA, rank_);
    const std::vector<int64_t> torch_shape(shape.begin(), shape.end());
    const auto weight_data =
        torch::randint(-8, 8, torch_shape, torch::TensorOptions().dtype(torch::kFloat32).device(device))
            .to(torch::kFloat8_e4m3fn)
            .contiguous();

    Tensor weight(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_FP8_E4M3, shape);
    Memcpy(weight.GetPtr<void>(), weight_data.data_ptr(), weight.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE);

    std::vector<size_t> scale_shape = shape;
    scale_shape[scale_shape.size() - 2] = DivRoundUp(scale_shape[scale_shape.size() - 2], size_t{128});
    scale_shape.back() = DivRoundUp(scale_shape.back(), size_t{128});
    const std::vector<int64_t> torch_scale_shape(scale_shape.begin(), scale_shape.end());
    const auto scale_data =
        (torch::rand(torch_scale_shape, torch::TensorOptions().dtype(torch::kFloat32).device(device)).abs() + 0.1f)
            .contiguous();
    Tensor scale(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_FP32, scale_shape);
    Memcpy(scale.GetPtr<void>(), scale_data.data_ptr(), scale.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE);

    const std::string scale_name = name + "_scale_inv";
    weights_map_[name] = weight;
    weights_map_[scale_name] = scale;
    weights_map_[name].weight_scales = &weights_map_[scale_name];
  }

  void OverwriteFp8(const BaseModelConfig& model_config) {
    SetDevice(rank_);
    // GDN geometry comes from the typed GdnConfig (populated by the config parser);
    // the legacy model_attributes string map is never filled.
    const auto& gdn = *model_config.gdn;
    const size_t hidden = model_config.hidden_units;
    const size_t head_dim = model_config.size_per_head;
    const size_t q_dim = model_config.head_num * head_dim;
    const size_t qkv_dim = (model_config.head_num + 2 * model_config.num_key_value_heads) * head_dim;
    const size_t key_dim = static_cast<size_t>(gdn.num_key_heads) * static_cast<size_t>(gdn.head_k_dim);
    const size_t value_heads = static_cast<size_t>(gdn.num_value_heads);
    const size_t value_dim = value_heads * static_cast<size_t>(gdn.head_v_dim);
    const size_t conv_dim = key_dim * 2 + value_dim;
    const size_t conv_kernel = static_cast<size_t>(gdn.conv_kernel_dim);
    const auto location = MemoryLocation::LOCATION_DEVICE;

    for (uint32_t layer_idx = 0; layer_idx < model_config.num_layer; ++layer_idx) {
      const std::string layer = fmt::format("model.layers.{}", layer_idx);
      if (gdn.IsFullAttentionLayer(layer_idx)) {
        const std::string prefix = layer + ".self_attn.";
        MakeFp8(prefix + "query_key_value.weight", {qkv_dim, hidden});
        MakeFp8(prefix + "attn_gate.weight", {q_dim, hidden});
        MakeFp8(prefix + "o_proj.weight", {hidden, q_dim});
        CreateWeight(prefix + "query_layernorm.weight", {head_dim}, model_config.weight_data_type, location);
        CreateWeight(prefix + "key_layernorm.weight", {head_dim}, model_config.weight_data_type, location);
      } else {
        const std::string prefix = layer + ".linear_attn.";
        MakeFp8(prefix + "in_proj_qkv.weight", {conv_dim, hidden});
        MakeFp8(prefix + "in_proj_z.weight", {value_dim, hidden});
        MakeFp8(prefix + "in_proj_b.weight", {value_heads, hidden});
        MakeFp8(prefix + "in_proj_a.weight", {value_heads, hidden});
        MakeFp8(prefix + "in_proj_ba.weight", {2 * value_heads, hidden});
        MakeFp8(prefix + "out_proj.weight", {hidden, value_dim});
        CreateWeight(prefix + "conv1d.weight", {conv_dim, 1, conv_kernel}, model_config.weight_data_type, location);
        CreateWeight(prefix + "A_log", {value_heads}, DataType::TYPE_FP32, location);
        CreateWeight(prefix + "dt_bias", {value_heads}, DataType::TYPE_FP32, location);
        CreateWeight(prefix + "norm.weight", {value_dim / value_heads}, model_config.weight_data_type, location);
      }

      MakeFp8(layer + ".mlp.gate_proj.weight", {model_config.inter_size, hidden});
      MakeFp8(layer + ".mlp.up_proj.weight", {model_config.inter_size, hidden});
      MakeFp8(layer + ".mlp.down_proj.weight", {hidden, model_config.inter_size});
    }
  }
};

class Qwen3_5DenseFp8ForwardTest : public Qwen3_5TestBase {};

TEST_F(Qwen3_5DenseFp8ForwardTest, ForwardTest) {
  // 虚拟模型几何：FakeWeight 供数，仅需 config.json 驱动 parser 建几何 + FP8 量化配置。
  const std::string model_dir = WriteVirtualModelConfig(R"JSON({
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "bos_token_id": 1,
    "eos_token_id": 2,
    "head_dim": 256,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "intermediate_size": 512,
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 16,
    "max_position_embeddings": 128,
    "model_type": "qwen3_5",
    "num_attention_heads": 32,
    "num_key_value_heads": 2,
    "num_hidden_layers": 4,
    "partial_rotary_factor": 0.25,
    "rms_norm_eps": 1e-06,
    "vocab_size": 2048,
    "quantization_config": {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128]},
    "torch_dtype": "bfloat16"
  })JSON");
  const auto config_path = WriteTestYaml(model_dir);
  InitializeTestEnvironment(model_dir, config_path);

  if (context->device->ext->GetComputeCapacity() != 90) {
    GTEST_SKIP() << "Block-fp8 GEMM requires SM90 (Hopper); skipping on this GPU.";
  }

  auto weight = std::make_shared<FakeQwen3_5DenseFp8Weight>(*model_config, runtime_config, 0);
  RunForward<Qwen3_5Model>(weight);
}
#endif  // ENABLE_CUDA
