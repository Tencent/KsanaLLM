/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

// Qwen3.5/3.6 dense + MoE weight loader 单测：CPU 部分测 FP8 scale 绑定，
// GPU 部分测 ProcessModelWeights/PostProcessModelWeights 各融合路径。无需真实 checkpoint。

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "configure/context.h"
#include "configure/environment.h"
#include "model_loader/weight_loader/model_weight_loader_factory.h"
#include "models/base/model_arch.h"
#include "models/base/utils.h"
#include "models/qwen3_5/qwen3_5_config.h"
#include "models/qwen3_5/qwen3_5_weight_loader.h"
#include "models/qwen3_5_moe/qwen3_5_moe_config.h"
#include "models/qwen3_5_moe/qwen3_5_moe_weight_loader.h"
#include "utils/ret_code.h"
#include "utils/singleton.h"

#if defined(ENABLE_DCU) || defined(ENABLE_CUDA)
#  include "device/device_utils.h"
#endif

#ifdef ENABLE_CUDA
#  include <torch/torch.h>

#  include "device/nvidia/nccl_utils.h"
#endif

using namespace ksana_llm;

#ifdef ENABLE_CUDA

// Shared fixture: TP1 + single-layer pipeline, no config file needed.
class Qwen35LoaderTestBase : public testing::Test {
 protected:
  void SetUpBase() {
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
    pc.lower_nextn_layer_idx = -1;  // MTP off
    pc.upper_nextn_layer_idx = -1;
    env_->SetPipelineConfig(pc);
  }

  void TearDownBase() {
    device_weights_.clear();
    DeviceSynchronize();
  }

  template <typename T>
  static T ReadDevice(const Tensor& tensor, size_t offset) {
    T value{};
    Memcpy(&value, tensor.GetPtr<T>() + offset, sizeof(T), MEMCPY_DEVICE_TO_HOST);
    DeviceSynchronize();
    return value;
  }

  // BF16 element as float (ReadDevice<float> would misalign on 2-byte tensors).
  static float ReadBf16(const Tensor& tensor, size_t offset) {
    const uint16_t bits = ReadDevice<uint16_t>(tensor, offset);
    return Bf16BitsToFloat(bits);
  }

  // Host-side BF16 tensor filled with one value.
  static Tensor HostBf16(const std::vector<size_t>& shape, float value) {
    Tensor t(MemoryLocation::LOCATION_HOST, DataType::TYPE_BF16, shape);
    uint16_t* p = reinterpret_cast<uint16_t*>(t.GetPtr<void>());
    const uint16_t bits = FloatToBf16Bits(value);
    std::fill_n(p, t.GetElementNumber(), bits);
    return t;
  }

  std::shared_ptr<Context> context_{nullptr};
  std::shared_ptr<Environment> env_{nullptr};
  std::unordered_map<std::string, Tensor> device_weights_;
};

// ---------------------------------------------------------------------------
// Dense block-FP8: FA q/gate deinterleave, QKV/scale concat and scale binding.
// Requires CUDA but no FP8 tensor-core support (sm86 CI runs it).
// ---------------------------------------------------------------------------
class Qwen35DenseFp8LoaderTest : public Qwen35LoaderTestBase {
 protected:
  void SetUp() override {
    SetUpBase();

    auto cfg = std::make_shared<Qwen35Config>();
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

    loader_ = std::make_shared<Qwen35WeightLoader>(model_config_, env_, context_);
  }

  void TearDown() override { TearDownBase(); }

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

  static constexpr size_t kHeadDim = 128;
  static constexpr size_t kNumHeads = 2;
  static constexpr size_t kKvHeads = 1;
  static constexpr size_t kHidden = 256;
  static constexpr size_t kBlock = 128;

  std::shared_ptr<BaseModelConfig> model_config_{nullptr};
  std::shared_ptr<Qwen35WeightLoader> loader_{nullptr};
};

TEST_F(Qwen35DenseFp8LoaderTest, PostProcessFaLayerFp8) {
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

// ---------------------------------------------------------------------------
// MoE block-FP8 experts: per-expert 2D gate/up/down merge into 3D
// [E, 2*moe_inter, hidden] / [E, hidden, moe_inter] with stacked 3D scales
// bound by pointer. Order contract: gate rows before up rows (both weight
// and scale), matching the [gate|up] fused-GEMM layout.
// ---------------------------------------------------------------------------
class Qwen35MoeExpertsFp8LoaderTest : public Qwen35LoaderTestBase {
 protected:
  void SetUp() override {
    SetUpBase();

    auto cfg = std::make_shared<Qwen35MoeConfig>();
    cfg->num_layer = 1;
    cfg->hidden_units = kHidden;
    cfg->moe_config.num_experts = kExperts;
    cfg->moe_config.moe_inter_size = kMoeInter;
    cfg->moe = &cfg->moe_config;
    cfg->has_shared_experts = true;
    cfg->moe_config.num_shared_experts = 1;
    cfg->moe_config.shared_expert_inter_size = kMoeInter;
    cfg->weight_data_type = DataType::TYPE_BF16;
    cfg->quant = &cfg->quant_config;
    cfg->quant_config.method = QUANT_BLOCK_FP8_E4M3;
    cfg->quant_config.is_fp8_blockwise = true;
    cfg->quant_config.weight_block_size = {kBlock, kBlock};
    model_config_ = cfg;

    loader_ = std::make_shared<Qwen35MoeWeightLoader>(model_config_, env_, context_);
  }

  void TearDown() override { TearDownBase(); }

  // Per-expert 2D FP8 weights + 2D block scales. Byte sentinels per projection
  // verify the merged [gate|up] row order; scale row (e, row, 0) = e*10 + row
  // verifies the stacked scale layout.
  void AddExpertHostWeights(std::unordered_map<std::string, Tensor>& host) {
    const std::string p = "model.layers.0.mlp.experts.";
    for (size_t e = 0; e < kExperts; ++e) {
      const std::string expert = p + std::to_string(e) + ".";
      for (const char* proj : {"gate_proj", "up_proj"}) {
        host[expert + proj + ".weight"] =
            Tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP8_E4M3, {kMoeInter, kHidden});
        host[expert + proj + ".weight_scale_inv"] =
            Tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_BF16, {kMoeInter / kBlock, kHidden / kBlock});
        const uint8_t tag = static_cast<uint8_t>(0x10 * (e + 1) + (proj == std::string("gate_proj") ? 1 : 2));
        std::memset(host[expert + proj + ".weight"].GetPtr<void>(), tag, kMoeInter * kHidden);

        auto* scale = host[expert + proj + ".weight_scale_inv"].GetPtr<bfloat16>();
        const size_t scale_cols = kHidden / kBlock;
        for (size_t row = 0; row < kMoeInter / kBlock; ++row) {
          std::fill_n(scale + row * scale_cols, scale_cols, bfloat16(static_cast<float>(10 * e + row + 1)));
        }
      }
      host[expert + "down_proj.weight"] =
          Tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP8_E4M3, {kHidden, kMoeInter});
      host[expert + "down_proj.weight_scale_inv"] =
          Tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_BF16, {kHidden / kBlock, kMoeInter / kBlock});
      std::memset(host[expert + "down_proj.weight"].GetPtr<void>(), 0x80 + e, kHidden * kMoeInter);
      std::fill_n(host[expert + "down_proj.weight_scale_inv"].GetPtr<bfloat16>(),
                  (kHidden / kBlock) * (kMoeInter / kBlock), bfloat16(static_cast<float>(7 + e)));
    }

    // Shared expert (BF16, not quantized): gate/up merged into gate_up_proj by
    // PostProcessSharedExpert; down_proj and the router gate go through as-is.
    const std::string shared = "model.layers.0.mlp.shared_expert.";
    host[shared + "gate_proj.weight"] = HostBf16({kMoeInter, kHidden}, 0.25f);
    host[shared + "up_proj.weight"] = HostBf16({kMoeInter, kHidden}, 0.5f);
    host[shared + "down_proj.weight"] = HostBf16({kHidden, kMoeInter}, 0.75f);
    host["model.layers.0.mlp.shared_expert_gate.weight"] = HostBf16({1, kHidden}, 0.5f);
    host["model.layers.0.mlp.gate.weight"] = HostBf16({kExperts, kHidden}, 1.0f);  // router
  }

  static constexpr size_t kExperts = 2;
  static constexpr size_t kMoeInter = 256;  // 2 scale rows per block-aligned proj
  static constexpr size_t kHidden = 256;
  static constexpr size_t kBlock = 128;

  std::shared_ptr<BaseModelConfig> model_config_{nullptr};
  std::shared_ptr<Qwen35MoeWeightLoader> loader_{nullptr};
};

TEST_F(Qwen35MoeExpertsFp8LoaderTest, ProcessExpertsProjFp8) {
  std::unordered_map<std::string, Tensor> host_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;
  AddExpertHostWeights(host_weights);

  ASSERT_TRUE(loader_->ProcessModelWeights(host_weights, 0, device_weights_, left_host_weights).OK());
  ASSERT_TRUE(loader_->PostProcessModelWeights(device_weights_, 0).OK());

  const std::string p = "model.layers.0.mlp.experts.";
  const std::string up_gate_name = p + "up_gate_proj.weight";
  const std::string down_name = p + "down_proj.weight";

  const Tensor& up_gate = device_weights_.at(up_gate_name);
  const Tensor& down = device_weights_.at(down_name);
  const Tensor& up_gate_scale = device_weights_.at(up_gate_name + "_scale_inv");
  const Tensor& down_scale = device_weights_.at(down_name + "_scale_inv");

  // Merged 3D shapes.
  ASSERT_EQ(up_gate.shape, (std::vector<size_t>{kExperts, 2 * kMoeInter, kHidden}));
  ASSERT_EQ(down.shape, (std::vector<size_t>{kExperts, kHidden, kMoeInter}));
  EXPECT_EQ(up_gate.dtype, DataType::TYPE_FP8_E4M3);
  EXPECT_EQ(down.dtype, DataType::TYPE_FP8_E4M3);

  // Scales stacked to 3D FP32 and bound by pointer.
  EXPECT_EQ(up_gate_scale.dtype, DataType::TYPE_FP32);
  ASSERT_EQ(up_gate_scale.shape, (std::vector<size_t>{kExperts, 2 * kMoeInter / kBlock, kHidden / kBlock}));
  EXPECT_EQ(up_gate.weight_scales, &up_gate_scale);
  EXPECT_EQ(down_scale.dtype, DataType::TYPE_FP32);
  ASSERT_EQ(down_scale.shape, (std::vector<size_t>{kExperts, kHidden / kBlock, kMoeInter / kBlock}));
  EXPECT_EQ(down.weight_scales, &down_scale);

  // Row order inside up_gate: expert 0 gate rows, then up rows, then expert 1.
  const size_t scale_cols = kHidden / kBlock;
  EXPECT_EQ(ReadDevice<uint8_t>(up_gate, 0), 0x11);
  EXPECT_EQ(ReadDevice<uint8_t>(up_gate, kMoeInter * kHidden), 0x12);
  EXPECT_EQ(ReadDevice<uint8_t>(up_gate, 2 * kMoeInter * kHidden), 0x21);
  EXPECT_EQ(ReadDevice<uint8_t>(down, 0), 0x80);
  EXPECT_EQ(ReadDevice<uint8_t>(down, kHidden * kMoeInter), 0x81);

  // Scale order follows the weight order: gate scale rows before up rows.
  EXPECT_FLOAT_EQ(ReadDevice<float>(up_gate_scale, 0), 1.0f);                // e0 gate row0
  EXPECT_FLOAT_EQ(ReadDevice<float>(up_gate_scale, scale_cols), 2.0f);       // e0 gate row1
  EXPECT_FLOAT_EQ(ReadDevice<float>(up_gate_scale, 2 * scale_cols), 1.0f);   // e0 up row0
  EXPECT_FLOAT_EQ(ReadDevice<float>(up_gate_scale, 4 * scale_cols), 11.0f);  // e1 gate row0
  EXPECT_FLOAT_EQ(ReadDevice<float>(down_scale, 0), 7.0f);                   // e0 row0
  EXPECT_FLOAT_EQ(ReadDevice<float>(down_scale, 4), 8.0f);                   // e1 row0

  // Per-expert 2D weights and scales are consumed by the merge.
  EXPECT_EQ(device_weights_.find(p + "0.gate_proj.weight"), device_weights_.end());
  EXPECT_EQ(device_weights_.find(p + "1.up_proj.weight"), device_weights_.end());
  EXPECT_EQ(device_weights_.find(p + "0.gate_proj.weight_scale_inv"), device_weights_.end());
  EXPECT_EQ(device_weights_.find(p + "1.down_proj.weight_scale_inv"), device_weights_.end());

  // Shared expert: gate+up merged into gate_up_proj ([gate|up] row order), then
  // transposed by the trailing permute block (MatMulLayer wants [in, out]).
  // down_proj and the router gate go through the same transpose.
  const std::string s = "model.layers.0.mlp.";
  const Tensor& shared_gate_up = device_weights_.at(s + "shared_expert.gate_up_proj.weight");
  ASSERT_EQ(shared_gate_up.shape, (std::vector<size_t>{kHidden, 2 * kMoeInter}));
  EXPECT_EQ(ReadDevice<uint16_t>(shared_gate_up, 0), FloatToBf16Bits(0.25f));
  EXPECT_EQ(ReadDevice<uint16_t>(shared_gate_up, kMoeInter), FloatToBf16Bits(0.5f));
  EXPECT_EQ(device_weights_.find(s + "shared_expert.gate_proj.weight"), device_weights_.end());
  EXPECT_EQ(device_weights_.find(s + "shared_expert.up_proj.weight"), device_weights_.end());
  ASSERT_EQ(device_weights_.at(s + "shared_expert.down_proj.weight").shape, (std::vector<size_t>{kMoeInter, kHidden}));
  ASSERT_EQ(device_weights_.at(s + "gate.weight").shape, (std::vector<size_t>{kHidden, kExperts}));
}

// ---------------------------------------------------------------------------
// Dense BF16 GDN path: linear_attn.* TP dispatch, norm +1 shift, A_log/dt_bias
// FP32 forcing, in_proj b+a merge, FA q_norm/k_norm alias registration.
// ---------------------------------------------------------------------------
class Qwen35DenseGdnLoaderTest : public Qwen35LoaderTestBase {
 protected:
  void SetUp() override {
    SetUpBase();

    auto cfg = std::make_shared<Qwen35Config>();
    cfg->num_layer = 1;
    cfg->hidden_units = kHidden;
    cfg->head_num = 4;
    cfg->size_per_head = 128;
    cfg->linear_num_key_heads = 2;
    cfg->linear_num_value_heads = 4;
    cfg->linear_key_head_dim = 128;
    cfg->linear_value_head_dim = 128;
    cfg->linear_conv_kernel_dim = 4;
    cfg->weight_data_type = DataType::TYPE_BF16;
    model_config_ = cfg;

    loader_ = std::make_shared<Qwen35WeightLoader>(model_config_, env_, context_);
  }

  void TearDown() override { TearDownBase(); }

  // GDN linear_attn.* family + shifted norms + FA q_norm/k_norm. All BF16/FP32
  // host tensors; values chosen so +1 shift and merges are byte-visible.
  void AddGdnHostWeights(std::unordered_map<std::string, Tensor>& host) {
    const std::string g = "model.layers.0.linear_attn.";
    const size_t conv_dim = 2 * kNumKh * kHeadK + kNumVh * kHeadV;  // 2*2*128 + 4*128 = 768
    const size_t value_dim = kNumVh * kHeadV;                       // 512

    host[g + "in_proj_qkv.weight"] = HostBf16({conv_dim, kHidden}, 0.25f);
    host[g + "in_proj_z.weight"] = HostBf16({value_dim, kHidden}, 0.5f);
    host[g + "in_proj_b.weight"] = HostBf16({kNumVh, kHidden}, 2.0f);
    host[g + "in_proj_a.weight"] = HostBf16({kNumVh, kHidden}, 3.0f);
    host[g + "conv1d.weight"] = HostBf16({conv_dim, 1, 4}, 0.125f);
    host[g + "out_proj.weight"] = HostBf16({kHidden, value_dim}, 0.75f);
    host[g + "norm.weight"] = HostBf16({kHeadV}, 0.5f);
    host[g + "A_log"] = HostScalarTensor(DataType::TYPE_BF16, {kNumVh}, 1.5f);
    host[g + "dt_bias"] = HostScalarTensor(DataType::TYPE_BF16, {kNumVh}, -0.5f);

    // Layer norms: HF 存偏移量，直拷；FA q_norm/k_norm 另注册 query/key_layernorm 别名。
    host["model.layers.0.input_layernorm.weight"] = HostBf16({kHidden}, 1.0f);
    host["model.layers.0.self_attn.q_norm.weight"] = HostBf16({128}, 0.5f);
    host["model.layers.0.self_attn.k_norm.weight"] = HostBf16({128}, -0.5f);
  }

  // FP32 or BF16 scalar-ish tensor filled with one value.
  static Tensor HostScalarTensor(DataType dtype, const std::vector<size_t>& shape, float value) {
    Tensor t(MemoryLocation::LOCATION_HOST, dtype, shape);
    if (dtype == DataType::TYPE_BF16) {
      std::fill_n(reinterpret_cast<uint16_t*>(t.GetPtr<void>()), t.GetElementNumber(), FloatToBf16Bits(value));
    } else if (dtype == DataType::TYPE_FP16) {
      std::fill_n(reinterpret_cast<uint16_t*>(t.GetPtr<void>()), t.GetElementNumber(), FloatToFp16Bits(value));
    } else {
      std::fill_n(t.GetPtr<float>(), t.GetElementNumber(), value);
    }
    return t;
  }

  static constexpr size_t kNumKh = 2;
  static constexpr size_t kNumVh = 4;
  static constexpr size_t kHeadK = 128;
  static constexpr size_t kHeadV = 128;
  static constexpr size_t kHidden = 256;

  std::shared_ptr<BaseModelConfig> model_config_{nullptr};
  std::shared_ptr<Qwen35WeightLoader> loader_{nullptr};
};

TEST_F(Qwen35DenseGdnLoaderTest, GdnWeightsShiftAndAlias) {
  std::unordered_map<std::string, Tensor> host_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;
  AddGdnHostWeights(host_weights);

  ASSERT_TRUE(loader_->PreProcessModelWeights(host_weights).OK());
  ASSERT_TRUE(loader_->ProcessModelWeights(host_weights, 0, device_weights_, left_host_weights).OK());
  ASSERT_TRUE(loader_->PostProcessModelWeights(device_weights_, 0).OK());

  const std::string g = "model.layers.0.linear_attn.";

  // GDN weights moved / TP-split (TP=1: verbatim) and dtype is target BF16.
  // linear_attn 投影经 Permute2D 转置为 [in, out]（MatMulLayer 契约）。
  // 注意 in_proj_qkv 与 in_proj_z **保持两个独立权重**：层内 proj_ws_ 是稠密顺序拼接的块，
  // 一次 GEMM 的行主序输出只在 T==1 时对得上（见 gated_deltanet_attention.h）。
  const Tensor& qkv = device_weights_.at(g + "in_proj_qkv.weight");
  ASSERT_EQ(qkv.shape, (std::vector<size_t>{kHidden, 2 * kNumKh * kHeadK + kNumVh * kHeadV}));
  EXPECT_FLOAT_EQ(ReadBf16(qkv, 0), 0.25f);
  const Tensor& z = device_weights_.at(g + "in_proj_z.weight");
  ASSERT_EQ(z.shape, (std::vector<size_t>{kHidden, kNumVh * kHeadV}));
  EXPECT_FLOAT_EQ(ReadBf16(z, 0), 0.5f);
  EXPECT_FLOAT_EQ(ReadBf16(device_weights_.at(g + "out_proj.weight"), 0), 0.75f);
  // conv1d / norm take the MoveToDevice fast path, shape preserved.
  const size_t conv_dim = 2 * kNumKh * kHeadK + kNumVh * kHeadV;
  ASSERT_EQ(device_weights_.at(g + "conv1d.weight").shape, (std::vector<size_t>{conv_dim, 1, 4}));

  // A_log / dt_bias are BF16 on disk but forced to FP32 by CastGdnFp32Params.
  const Tensor& a_log = device_weights_.at(g + "A_log");
  EXPECT_EQ(a_log.dtype, DataType::TYPE_FP32);
  EXPECT_FLOAT_EQ(ReadDevice<float>(a_log, 0), 1.5f);
  EXPECT_EQ(device_weights_.at(g + "dt_bias").dtype, DataType::TYPE_FP32);
  EXPECT_FLOAT_EQ(ReadDevice<float>(device_weights_.at(g + "dt_bias"), 0), -0.5f);

  // in_proj b+a merged into in_proj_ba with b first, then transposed to [in, out]:
  // b occupies cols [0, kNumVh), a cols [kNumVh, 2*kNumVh)（列主 flat = in*2*kNumVh + out）.
  const std::string ba_name = g + "in_proj_ba.weight";
  const Tensor& ba = device_weights_.at(ba_name);
  ASSERT_EQ(ba.shape, (std::vector<size_t>{kHidden, 2 * kNumVh}));
  EXPECT_FLOAT_EQ(ReadBf16(ba, 0), 2.0f);           // b occupies cols [0, kNumVh)
  EXPECT_FLOAT_EQ(ReadBf16(ba, kNumVh), 3.0f);      // a cols after b
  EXPECT_EQ(device_weights_.find(g + "in_proj_b.weight"), device_weights_.end());
  EXPECT_EQ(device_weights_.find(g + "in_proj_a.weight"), device_weights_.end());

  // Layer norms: HF 存偏移量 (w-1)，loader 拷贝后 +1 再上卡（造数 1.0 -> 2.0）。
  EXPECT_FLOAT_EQ(ReadBf16(device_weights_.at("model.layers.0.input_layernorm.weight"), 0), 2.0f);

  // FA q_norm/k_norm: 同样 +1 还原 + registered under the query/key_layernorm alias.
  const std::string q_norm = "model.layers.0.self_attn.q_norm.weight";
  const std::string q_norm_alias = "model.layers.0.self_attn.query_layernorm.weight";
  ASSERT_NE(device_weights_.find(q_norm_alias), device_weights_.end());
  EXPECT_FLOAT_EQ(ReadBf16(device_weights_.at(q_norm), 0), 1.5f);
  EXPECT_FLOAT_EQ(ReadBf16(device_weights_.at(q_norm_alias), 0), 1.5f);
  EXPECT_FLOAT_EQ(ReadBf16(device_weights_.at("model.layers.0.self_attn.key_layernorm.weight"), 0), 0.5f);
}

// AddOneToRmsNormWeightInPlace 的 FP32/FP16 分支：拷贝 +1 上卡后
// CastGdnFp32ParamsAndTargetDtype 转回 weight_data_type（BF16）。
TEST_F(Qwen35DenseGdnLoaderTest, NormShiftFp32AndFp16Branches) {
  std::unordered_map<std::string, Tensor> host_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;
  host_weights["model.layers.0.input_layernorm.weight"] = HostScalarTensor(DataType::TYPE_FP32, {kHidden}, 1.5f);
  host_weights["model.layers.0.post_attention_layernorm.weight"] =
      HostScalarTensor(DataType::TYPE_FP16, {kHidden}, 0.25f);

  ASSERT_TRUE(loader_->ProcessModelWeights(host_weights, 0, device_weights_, left_host_weights).OK());
  ASSERT_TRUE(loader_->PostProcessModelWeights(device_weights_, 0).OK());

  EXPECT_FLOAT_EQ(ReadBf16(device_weights_.at("model.layers.0.input_layernorm.weight"), 0), 2.5f);
  EXPECT_FLOAT_EQ(ReadBf16(device_weights_.at("model.layers.0.post_attention_layernorm.weight"), 0), 1.25f);
}

// ---------------------------------------------------------------------------
// Key remapping: language_model.* prefix strip, mtp.layers.0.* -> layer
// num_layer remap, tied lm_head materialization, mtp.fc transpose.
// ---------------------------------------------------------------------------
class Qwen35RemapTest : public Qwen35LoaderTestBase {
 protected:
  void SetUp() override {
    SetUpBase();

    auto cfg = std::make_shared<Qwen35Config>();
    cfg->num_layer = 2;
    cfg->hidden_units = kHidden;
    cfg->tie_word_embeddings = true;
    cfg->weight_data_type = DataType::TYPE_BF16;
    model_config_ = cfg;
    loader_ = std::make_shared<Qwen35WeightLoader>(model_config_, env_, context_);
  }

  void TearDown() override { TearDownBase(); }

  static constexpr size_t kHidden = 256;

  std::shared_ptr<BaseModelConfig> model_config_{nullptr};
  std::shared_ptr<Qwen35WeightLoader> loader_{nullptr};
};

TEST_F(Qwen35RemapTest, LanguageModelStripMtpRemapAndTiedLmHead) {
  std::unordered_map<std::string, Tensor> host_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;
  host_weights["model.language_model.embed_tokens.weight"] = HostBf16({16, kHidden}, 0.125f);
  host_weights["model.language_model.layers.1.mlp.gate_proj.weight"] = HostBf16({8, kHidden}, 0.25f);
  host_weights["mtp.layers.0.self_attn.q_proj.weight"] = HostBf16({8, kHidden}, 0.375f);
  // mtp.fc is [H, 2H]; SplitOptTrans(transpose=true) yields [2H, H] under TP1.
  // Fill by column so the transpose is byte-visible: host (r, c) = c.
  Tensor fc(MemoryLocation::LOCATION_HOST, DataType::TYPE_BF16, {kHidden, 2 * kHidden});
  {
    uint16_t* p = reinterpret_cast<uint16_t*>(fc.GetPtr<void>());
    for (size_t r = 0; r < kHidden; ++r) {
      for (size_t c = 0; c < 2 * kHidden; ++c) {
        p[r * 2 * kHidden + c] = FloatToBf16Bits(static_cast<float>(c));
      }
    }
  }
  host_weights["mtp.fc.weight"] = fc;

  ASSERT_TRUE(loader_->ProcessModelWeights(host_weights, 0, device_weights_, left_host_weights).OK());

  // language_model.* stripped to model.*.
  const Tensor& embed = device_weights_.at("model.embed_tokens.weight");
  ASSERT_EQ(embed.shape, (std::vector<size_t>{16, kHidden}));
  EXPECT_EQ(device_weights_.find("model.language_model.embed_tokens.weight"), device_weights_.end());

  // Tied embeddings materialize lm_head from the same host tensor.
  const Tensor& lm_head = device_weights_.at("lm_head.weight");
  ASSERT_EQ(lm_head.shape, (std::vector<size_t>{16, kHidden}));

  const Tensor& gate = device_weights_.at("model.layers.1.mlp.gate_proj.weight");
  ASSERT_EQ(gate.shape, (std::vector<size_t>{8, kHidden}));

  // mtp.layers.0.* -> model.layers.{num_layer}.* (num_layer = 2).
  const Tensor& mtp_q = device_weights_.at("model.layers.2.self_attn.q_proj.weight");
  ASSERT_EQ(mtp_q.shape, (std::vector<size_t>{8, kHidden}));
  EXPECT_EQ(device_weights_.find("mtp.layers.0.self_attn.q_proj.weight"), device_weights_.end());

  // mtp.fc transposed: dev (c, r) = host (r, c) = c. Probe small columns only —
  // BF16 (7-bit mantissa) rounds e.g. 511.0f to 512.0f, so large values are
  // not assertion-safe.
  const Tensor& fc_dev = device_weights_.at("mtp.fc.weight");
  ASSERT_EQ(fc_dev.shape, (std::vector<size_t>{2 * kHidden, kHidden}));
  EXPECT_FLOAT_EQ(ReadBf16(fc_dev, 0), 0.0f);
  EXPECT_FLOAT_EQ(ReadBf16(fc_dev, kHidden), 1.0f);
  EXPECT_FLOAT_EQ(ReadBf16(fc_dev, 2 * kHidden), 2.0f);  // dev (2, 0) = host (0, 2)
}

// ---------------------------------------------------------------------------
// TP>1 GDN in_proj_qkv: Q/K/V row-block re-slicing into [kl*2+vl] merged rows
// for the local rank, and the kg/vg % tp divisibility guard.
// ---------------------------------------------------------------------------
class Qwen35TpSplitTest : public Qwen35LoaderTestBase {
 protected:
  void SetUp() override {
    SetUpBase();
    SetTp(2);

    auto cfg = std::make_shared<Qwen35Config>();
    cfg->num_layer = 1;
    cfg->hidden_units = kHidden;
    cfg->linear_num_key_heads = kNumKh;
    cfg->linear_num_value_heads = kNumVh;
    cfg->linear_key_head_dim = kHeadK;
    cfg->linear_value_head_dim = kHeadV;
    cfg->linear_conv_kernel_dim = 4;
    cfg->weight_data_type = DataType::TYPE_BF16;
    model_config_ = cfg;
    loader_ = std::make_shared<Qwen35WeightLoader>(model_config_, env_, context_);
  }

  void TearDown() override { TearDownBase(); }

  // Switch the process-wide TP/world size; must precede loader construction
  // (the loader reads tp_ from the env runtime config).
  void SetTp(size_t tp) {
    env_->SetTensorParallelSize(tp);
    context_->global.reset(new GlobalContext(tp, 1, 1, env_));
    PipelineConfig pc;
    pc.world_size = static_cast<int>(tp);
    pc.node_rank = static_cast<int>(tp) - 1;  // last worker
    pc.master_host = "127.0.0.1";
    pc.master_port = 34567;
    pc.lower_layer_idx = 0;
    pc.upper_layer_idx = 0;
    pc.lower_nextn_layer_idx = -1;
    pc.upper_nextn_layer_idx = -1;
    env_->SetPipelineConfig(pc);
    context_->global->InitDistributedConfig();
  }

  // in_proj_qkv rows filled with their row index (BF16-exact for i < 2048).
  Tensor HostInProjQkv(size_t conv_dim) {
    Tensor t(MemoryLocation::LOCATION_HOST, DataType::TYPE_BF16, {conv_dim, kHidden});
    uint16_t* p = reinterpret_cast<uint16_t*>(t.GetPtr<void>());
    for (size_t r = 0; r < conv_dim; ++r) {
      std::fill_n(p + r * kHidden, kHidden, FloatToBf16Bits(static_cast<float>(r)));
    }
    return t;
  }

  static constexpr size_t kNumKh = 2;
  static constexpr size_t kNumVh = 4;
  static constexpr size_t kHeadK = 128;
  static constexpr size_t kHeadV = 128;
  static constexpr size_t kHidden = 256;

  std::shared_ptr<BaseModelConfig> model_config_{nullptr};
  std::shared_ptr<Qwen35WeightLoader> loader_{nullptr};
};

TEST_F(Qwen35TpSplitTest, InProjQkvTp2MergedRowBlocks) {
  // conv_dim = 2*2*128 + 4*128 = 768; kg = num_kh*hk = 256, vg = 512.
  // Rank 1 (rank_off=1) keeps Q rows [128, 256), K rows [384, 512),
  // V rows [768, 1024) (2kg + rank_off*vl = 512 + 256), merged as [Q|K|V]
  // into [kl*2+vl, hidden] = [512, 256].
  const size_t conv_dim = 2 * kNumKh * kHeadK + kNumVh * kHeadV;  // 768
  std::unordered_map<std::string, Tensor> host_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;
  host_weights["model.layers.0.linear_attn.in_proj_qkv.weight"] = HostInProjQkv(conv_dim);

  ASSERT_TRUE(loader_->ProcessModelWeights(host_weights, 1, device_weights_, left_host_weights).OK());

  const Tensor& merged = device_weights_.at("model.layers.0.linear_attn.in_proj_qkv.weight");
  const size_t kl = 128;  // kg / tp
  const size_t vl = 256;  // vg / tp
  ASSERT_EQ(merged.shape, (std::vector<size_t>{kl * 2 + vl, kHidden}));
  EXPECT_FLOAT_EQ(ReadBf16(merged, 0), 128.0f);                   // Q seg: host rows [128, 256)
  EXPECT_FLOAT_EQ(ReadBf16(merged, kl * kHidden), 384.0f);        // K seg: host rows [384, 512)
  EXPECT_FLOAT_EQ(ReadBf16(merged, (kl * 2) * kHidden), 768.0f);  // V seg: host rows [768, 1024)
}

TEST_F(Qwen35TpSplitTest, KgNotDivisibleByTpThrows) {
  // tp=3 with a single key head: kg = 1*128 = 128, 128 % 3 != 0.
  SetTp(3);
  auto cfg = std::make_shared<Qwen35Config>();
  cfg->num_layer = 1;
  cfg->hidden_units = kHidden;
  cfg->linear_num_key_heads = 1;
  cfg->linear_num_value_heads = kNumVh;
  cfg->linear_key_head_dim = kHeadK;
  cfg->linear_value_head_dim = kHeadV;
  cfg->linear_conv_kernel_dim = 4;
  cfg->weight_data_type = DataType::TYPE_BF16;
  auto loader3 = std::make_shared<Qwen35WeightLoader>(cfg, env_, context_);

  const size_t conv_dim = 2 * 1 * kHeadK + kNumVh * kHeadV;  // 768
  std::unordered_map<std::string, Tensor> host_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;
  host_weights["model.layers.0.linear_attn.in_proj_qkv.weight"] = HostInProjQkv(conv_dim);

  EXPECT_THROW(loader3->ProcessModelWeights(host_weights, 1, device_weights_, left_host_weights), std::runtime_error);
}

// Dense MLP：gate+up 合并转置为 gate_up_proj，down 转置，FP32->目标 dtype（scale 保持 FP32）。
class Qwen35MlpMergeTest : public Qwen35LoaderTestBase {
 protected:
  void SetUp() override {
    SetUpBase();

    auto cfg = std::make_shared<Qwen35Config>();
    cfg->num_layer = 1;
    cfg->hidden_units = kHidden;
    cfg->head_num = 4;
    cfg->size_per_head = 128;
    cfg->weight_data_type = DataType::TYPE_FP16;  // FP32 disk weights cast down
    model_config_ = cfg;
    loader_ = std::make_shared<Qwen35WeightLoader>(model_config_, env_, context_);
  }

  void TearDown() override { TearDownBase(); }

  static Tensor HostF32(const std::vector<size_t>& shape, float value) {
    Tensor t(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP32, shape);
    std::fill_n(t.GetPtr<float>(), t.GetElementNumber(), value);
    return t;
  }

  static constexpr size_t kHidden = 256;
  static constexpr size_t kInter = 512;

  std::shared_ptr<BaseModelConfig> model_config_{nullptr};
  std::shared_ptr<Qwen35WeightLoader> loader_{nullptr};
};

TEST_F(Qwen35MlpMergeTest, GateUpMergedTransposedAndCast) {
  std::unordered_map<std::string, Tensor> host_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;
  host_weights["model.layers.0.mlp.gate_proj.weight"] = HostF32({kInter, kHidden}, 0.25f);
  host_weights["model.layers.0.mlp.up_proj.weight"] = HostF32({kInter, kHidden}, 0.5f);
  host_weights["model.layers.0.mlp.down_proj.weight"] = HostF32({kHidden, kInter}, 0.75f);
  host_weights["model.layers.0.mlp.down_proj.weight_scale_inv"] = HostF32({2, 4}, 2.0f);

  ASSERT_TRUE(loader_->ProcessModelWeights(host_weights, 0, device_weights_, left_host_weights).OK());
  ASSERT_TRUE(loader_->PostProcessModelWeights(device_weights_, 0).OK());

  const std::string p = "model.layers.0.mlp.";

  // gate+up merged (gate rows first) then transposed: [hidden, 2*inter].
  const Tensor& gate_up = device_weights_.at(p + "gate_up_proj.weight");
  ASSERT_EQ(gate_up.shape, (std::vector<size_t>{kHidden, 2 * kInter}));
  EXPECT_EQ(gate_up.dtype, DataType::TYPE_FP16);
  EXPECT_EQ(ReadDevice<uint16_t>(gate_up, 0), FloatToFp16Bits(0.25f));      // gate col 0 -> row 0
  EXPECT_EQ(ReadDevice<uint16_t>(gate_up, kInter), FloatToFp16Bits(0.5f));  // up col 0 -> (0, kInter)
  EXPECT_EQ(device_weights_.find(p + "gate_proj.weight"), device_weights_.end());
  EXPECT_EQ(device_weights_.find(p + "up_proj.weight"), device_weights_.end());

  // down_proj transposed to [inter, hidden] and cast to FP16.
  const Tensor& down = device_weights_.at(p + "down_proj.weight");
  ASSERT_EQ(down.shape, (std::vector<size_t>{kInter, kHidden}));
  EXPECT_EQ(down.dtype, DataType::TYPE_FP16);
  EXPECT_EQ(ReadDevice<uint16_t>(down, 0), FloatToFp16Bits(0.75f));

  // Scales are forced to FP32 (already FP32 on disk, unchanged) and kept.
  const Tensor& scale = device_weights_.at(p + "down_proj.weight_scale_inv");
  EXPECT_EQ(scale.dtype, DataType::TYPE_FP32);
  ASSERT_EQ(scale.shape, (std::vector<size_t>{2, 4}));
}

// FP8 GDN：in_proj b+a 合并并携带合并后 FP32 scale；FP8 权重跳过 gate_up 合并。
class Qwen35Fp8GdnMergeTest : public Qwen35LoaderTestBase {
 protected:
  void SetUp() override {
    SetUpBase();

    auto cfg = std::make_shared<Qwen35Config>();
    cfg->num_layer = 1;
    cfg->hidden_units = kHidden;
    cfg->head_num = 4;
    cfg->size_per_head = 128;
    cfg->linear_num_key_heads = 2;
    cfg->linear_num_value_heads = 4;
    cfg->linear_key_head_dim = 128;
    cfg->linear_value_head_dim = 128;
    cfg->linear_conv_kernel_dim = 4;
    cfg->weight_data_type = DataType::TYPE_BF16;
    cfg->quant = &cfg->quant_config;
    cfg->quant_config.method = QUANT_BLOCK_FP8_E4M3;
    cfg->quant_config.is_fp8_blockwise = true;
    cfg->quant_config.weight_block_size = {128, 128};
    model_config_ = cfg;
    loader_ = std::make_shared<Qwen35WeightLoader>(model_config_, env_, context_);
  }

  void TearDown() override { TearDownBase(); }

  static Tensor HostFp8(const std::vector<size_t>& shape, uint8_t tag) {
    Tensor t(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP8_E4M3, shape);
    std::memset(t.GetPtr<void>(), tag, t.GetTotalBytes());
    return t;
  }

  static Tensor HostScale(const std::vector<size_t>& shape, float value) {
    Tensor t(MemoryLocation::LOCATION_HOST, DataType::TYPE_BF16, shape);
    std::fill_n(reinterpret_cast<uint16_t*>(t.GetPtr<void>()), t.GetElementNumber(), FloatToBf16Bits(value));
    return t;
  }

  static constexpr size_t kHidden = 256;
  static constexpr size_t kInter = 256;
  static constexpr size_t kNumVh = 4;
  static constexpr size_t kScaleCols = 2;  // kHidden / 128

  std::shared_ptr<BaseModelConfig> model_config_{nullptr};
  std::shared_ptr<Qwen35WeightLoader> loader_{nullptr};
};

TEST_F(Qwen35Fp8GdnMergeTest, InProjBaScaleMergedAndDenseMlpFp8Skipped) {
  const std::string g = "model.layers.0.linear_attn.";
  std::unordered_map<std::string, Tensor> host_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;

  // GDN in_proj b/a + their block scales.
  host_weights[g + "in_proj_b.weight"] = HostFp8({kNumVh, kHidden}, 0x0B);
  host_weights[g + "in_proj_b.weight_scale_inv"] = HostScale({1, kScaleCols}, 1.0f);
  host_weights[g + "in_proj_a.weight"] = HostFp8({kNumVh, kHidden}, 0x0C);
  host_weights[g + "in_proj_a.weight_scale_inv"] = HostScale({1, kScaleCols}, 2.0f);

  // FP8 的 gate_up 合并必须跳过（BlockwiseMatMul 需要 [out, in] + scale 布局）。
  const std::string p = "model.layers.0.mlp.";
  host_weights[p + "gate_proj.weight"] = HostFp8({kInter, kHidden}, 0x21);
  host_weights[p + "gate_proj.weight_scale_inv"] = HostScale({2, kScaleCols}, 3.0f);
  host_weights[p + "up_proj.weight"] = HostFp8({kInter, kHidden}, 0x22);
  host_weights[p + "up_proj.weight_scale_inv"] = HostScale({2, kScaleCols}, 4.0f);
  host_weights[p + "down_proj.weight"] = HostFp8({kHidden, kInter}, 0x23);
  host_weights[p + "down_proj.weight_scale_inv"] = HostScale({2, 2}, 5.0f);

  ASSERT_TRUE(loader_->ProcessModelWeights(host_weights, 0, device_weights_, left_host_weights).OK());
  ASSERT_TRUE(loader_->PostProcessModelWeights(device_weights_, 0).OK());

  // in_proj b+a merged into in_proj_ba with scales stacked ([b|a] row order).
  const Tensor& ba = device_weights_.at(g + "in_proj_ba.weight");
  ASSERT_EQ(ba.shape, (std::vector<size_t>{2 * kNumVh, kHidden}));
  EXPECT_EQ(ba.dtype, DataType::TYPE_FP8_E4M3);
  EXPECT_EQ(ReadDevice<uint8_t>(ba, 0), 0x0B);
  EXPECT_EQ(ReadDevice<uint8_t>(ba, kNumVh * kHidden), 0x0C);
  EXPECT_EQ(device_weights_.find(g + "in_proj_b.weight"), device_weights_.end());
  EXPECT_EQ(device_weights_.find(g + "in_proj_a.weight"), device_weights_.end());

  const Tensor& ba_scale = device_weights_.at(g + "in_proj_ba.weight_scale_inv");
  ASSERT_EQ(ba_scale.shape, (std::vector<size_t>{2, kScaleCols}));
  EXPECT_EQ(ba_scale.dtype, DataType::TYPE_FP32);
  EXPECT_FLOAT_EQ(ReadDevice<float>(ba_scale, 0), 1.0f);           // b scale rows
  EXPECT_FLOAT_EQ(ReadDevice<float>(ba_scale, kScaleCols), 2.0f);  // a scale rows
  EXPECT_EQ(ba.weight_scales, &ba_scale);

  // FP8 MLP untouched: no gate_up_proj, no transpose, scales bound.
  const Tensor& gate = device_weights_.at(p + "gate_proj.weight");
  ASSERT_EQ(gate.shape, (std::vector<size_t>{kInter, kHidden}));
  EXPECT_EQ(device_weights_.find(p + "gate_up_proj.weight"), device_weights_.end());
  const Tensor& down = device_weights_.at(p + "down_proj.weight");
  ASSERT_EQ(down.shape, (std::vector<size_t>{kHidden, kInter}));
  EXPECT_EQ(gate.weight_scales, &device_weights_.at(p + "gate_proj.weight_scale_inv"));
  EXPECT_EQ(down.weight_scales, &device_weights_.at(p + "down_proj.weight_scale_inv"));
}

// Wiring: weight-loader factory resolves both archs to their concrete loaders.
class Qwen35WeightLoaderFactoryTest : public Qwen35LoaderTestBase {
 protected:
  void SetUp() override {
    SetUpBase();
    auto cfg = std::make_shared<Qwen35Config>();
    cfg->num_layer = 2;
    model_config_ = cfg;
  }

  void TearDown() override { TearDownBase(); }

  std::shared_ptr<Qwen35Config> model_config_{nullptr};
};

TEST_F(Qwen35WeightLoaderFactoryTest, ResolvesDenseAndMoe) {
  std::shared_ptr<BaseModelWeightLoader> loader;
  ASSERT_TRUE(ModelWeightLoaderFactory::CreateModelWeightLoader(ModelArchitecture::ARCH_QWEN3_5, model_config_, env_,
                                                                context_, loader)
                  .OK());
  EXPECT_NE(std::dynamic_pointer_cast<Qwen35WeightLoader>(loader), nullptr);

  auto moe_cfg = std::make_shared<Qwen35MoeConfig>();
  ASSERT_TRUE(ModelWeightLoaderFactory::CreateModelWeightLoader(ModelArchitecture::ARCH_QWEN3_5_MOE, moe_cfg, env_,
                                                                context_, loader)
                  .OK());
  EXPECT_NE(std::dynamic_pointer_cast<Qwen35MoeWeightLoader>(loader), nullptr);
}

#endif  // ENABLE_CUDA

// ============ CPU-only tests（不依赖 CUDA；昆仑 CI 无 ENABLE_CUDA 也能跑）============

// CPU 基类：纯配置状态（env + GlobalContext），无 device/nccl。
class Qwen35LoaderCpuBase : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    env_ = Singleton<Environment>::GetInstance();
    env_->SetTensorParallelSize(1);
    context_ = std::make_shared<Context>();
    context_->global.reset(new GlobalContext(1, 1, 1, env_));
    SetPipeline(1, 0, false, -1, -1);
  }

  void TearDown() override { loader_.reset(); }

  // Refresh env pipeline config + GlobalContext（loader 构造时快照 pipeline_config_）。
  void SetPipeline(int world_size, int node_rank, bool mtp_enabled, int lower, int upper) {
    PipelineConfig pc;
    pc.world_size = world_size;
    pc.node_rank = node_rank;
    pc.master_host = "127.0.0.1";
    pc.master_port = 34567;
    pc.lower_layer_idx = lower;
    pc.upper_layer_idx = upper;
    pc.lower_nextn_layer_idx = mtp_enabled ? 0 : -1;
    pc.upper_nextn_layer_idx = mtp_enabled ? 0 : -1;
    env_->SetPipelineConfig(pc);
    context_->global->InitDistributedConfig();
  }

  std::shared_ptr<Environment> env_;
  std::shared_ptr<Context> context_;
  std::shared_ptr<Qwen35WeightLoader> loader_;
};

#if defined(ENABLE_CUDA) || defined(ENABLE_DCU)
class Qwen35MoeInt8LoaderTest : public Qwen35LoaderCpuBase {
 protected:
  void SetUp() override {
    Qwen35LoaderCpuBase::SetUp();
    ASSERT_TRUE(env_->GetRuntimeConfig(saved_config_).OK());
    int devices = 0;
    GetDeviceCount(&devices);
    if (!devices) GTEST_SKIP() << "Requires a device";
    context_->device = std::make_shared<DeviceContext>(1);
    SetPipeline(1, 0, false, 0, 0);
    env_->SetExpertParallelSize(1);
    env_->SetTensorParallelSize(2);
    auto cfg = std::make_shared<Qwen35MoeConfig>();
    cfg->num_layer = 1;
    cfg->hidden_units = kHidden;
    cfg->moe_config.num_experts = kExperts;
    cfg->moe_config.moe_inter_size = kInter;
    cfg->has_shared_experts = false;
    cfg->weight_data_type = TYPE_BF16;
    cfg->quant_config.method = QUANT_W8A8_DCU;
    loader_ = std::make_shared<Qwen35MoeWeightLoader>(cfg, env_, context_);
  }

  void TearDown() override {
    Qwen35LoaderCpuBase::TearDown();
    env_->SetRuntimeConfig(saved_config_);
  }

  static constexpr size_t kExperts = 2;
  static constexpr size_t kHidden = 6;
  static constexpr size_t kInter = 4;
  const std::string prefix_ = "model.layers.0.mlp.experts.";
  RuntimeConfig saved_config_;
};

TEST_F(Qwen35MoeInt8LoaderTest, PerExpertInt8ScalesFollowOutputRowsOnBothTpRanks) {
  std::unordered_map<std::string, Tensor> host;
  for (size_t e = 0; e < kExperts; ++e) {
    int base = 1 + 32 * e;
    for (const std::string proj : {"gate_proj", "up_proj", "down_proj"}) {
      const auto key = prefix_ + std::to_string(e) + "." + proj + ".weight";
      const bool down = proj == "down_proj";
      const size_t rows = down ? kHidden : kInter;
      host[key] = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT8, {rows, down ? kInter : kHidden});
      std::memset(host[key].GetPtr<void>(), base, host[key].GetTotalBytes());
      Tensor scale(MemoryLocation::LOCATION_HOST, TYPE_BF16, {rows, 1});
      for (size_t row = 0; row < rows; ++row) {
        scale.GetPtr<uint16_t>()[row] = FloatToBf16Bits(static_cast<float>(base + row));
      }
      host[key + "_scale"] = std::move(scale);
      base += 8;
    }
  }

  for (int rank : {0, 1}) {
    SCOPED_TRACE(rank);
    std::unordered_map<std::string, Tensor> device, left;
    ASSERT_TRUE(loader_->ProcessModelWeights(host, rank, device, left).OK());
    ASSERT_TRUE(left.empty());
    const auto status = loader_->PostProcessModelWeights(device, rank);
    ASSERT_TRUE(status.OK()) << status.GetMessage();
    for (const std::string proj : {"up_gate_proj", "down_proj"}) {
      const bool down = proj == "down_proj";
      const size_t rows = down ? kHidden : kInter;
      const size_t cols = down ? kInter / 2 : kHidden;
      const auto& weight = device.at(prefix_ + proj + ".weight");
      const auto& scale = device.at(prefix_ + proj + ".weight_scale");
      ASSERT_EQ(weight.shape, (std::vector<size_t>{kExperts, rows, cols}));
      ASSERT_EQ(weight.weight_scales, &scale);
      ASSERT_EQ(scale.shape, (std::vector<size_t>{kExperts, rows, 1}));
      ASSERT_EQ(scale.dtype, TYPE_FP32);
      std::vector<float> actual(kExperts * rows);
      Memcpy(actual.data(), scale.GetPtr<void>(), actual.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);
      for (size_t e = 0; e < kExperts; ++e) {
        for (size_t row = 0; row < rows; ++row) {
          const size_t channel = down ? 16 + row : (row / 2) * 8 + 2 * rank + row % 2;
          EXPECT_FLOAT_EQ(actual[rows * e + row], 1 + 32 * e + channel);
        }
      }
    }
  }
}

TEST_F(Qwen35MoeInt8LoaderTest, RejectsChannelScaleWithWrongProjectionRows) {
  for (const std::string proj : {"gate_proj", "up_proj", "down_proj"}) {
    const auto key = prefix_ + "0." + proj + ".weight_scale";
    const size_t wrong_rows = proj == "down_proj" ? kInter : kHidden;
    std::unordered_map<std::string, Tensor> host, device, left;
    host[key] = Tensor(MemoryLocation::LOCATION_HOST, TYPE_FP32, {wrong_rows, 1});
    const auto status = loader_->ProcessModelWeights(host, 0, device, left);
    EXPECT_EQ(status.GetCode(), RET_MODEL_LOAD_FAILED) << key;
    EXPECT_NE(status.GetMessage().find(key), std::string::npos);
  }
}

TEST_F(Qwen35MoeInt8LoaderTest, RejectsIncompleteOrMalformedExpertBeforeMerge) {
  const auto gate = prefix_ + "0.gate_proj.weight";
  const auto scale = gate + "_scale";
  std::unordered_map<std::string, Tensor> device;
  device[prefix_ + "0.down_proj.weight"] = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, {kHidden, kInter / 2});

  auto expect_invalid_gate = [&] {
    const auto status = loader_->PostProcessModelWeights(device, 0);
    EXPECT_EQ(status.GetCode(), RET_MODEL_LOAD_FAILED);
    EXPECT_NE(status.GetMessage().find(gate), std::string::npos);
  };
  expect_invalid_gate();  // Missing weight.
  device[gate] = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, {kInter / 2, kHidden});
  expect_invalid_gate();  // Missing scale.
  device[scale] = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {1, kInter / 2});
  expect_invalid_gate();  // Scale has one column per channel instead of one row.
  device[scale].shape = {kInter / 2, 1};
  device[gate].shape = {kHidden, kInter / 2};
  expect_invalid_gate();  // Weight has the wrong shard shape.
}
#endif

// 暴露基类 protected 的 BindFp8WeightScales 供单测使用。
class Qwen35WeightScaleExpose : public Qwen35WeightLoader {
 public:
  using Qwen35WeightLoader::Qwen35WeightLoader;
  Status BindScales(std::unordered_map<std::string, Tensor>& weights) { return BindFp8WeightScales(weights); }
};

// BindFp8WeightScales：FP8 权重须有指针绑定的 scale 兄弟项（纯 host map 逻辑）。
class Qwen35WeightScaleTest : public Qwen35LoaderCpuBase {
 protected:
  void SetUp() override {
    Qwen35LoaderCpuBase::SetUp();
    auto cfg = std::make_shared<Qwen35Config>();
    loader_ = std::make_shared<Qwen35WeightScaleExpose>(cfg, env_, context_);
  }
  std::shared_ptr<Qwen35WeightScaleExpose> loader_;
};

TEST_F(Qwen35WeightScaleTest, MissingFp8ScaleFails) {
  std::unordered_map<std::string, Tensor> weights;
  weights["model.layers.0.linear_attn.in_proj_qkv.weight"].dtype = DataType::TYPE_FP8_E4M3;

  Status status = loader_->BindScales(weights);
  EXPECT_FALSE(status.OK());
  EXPECT_EQ(status.GetCode(), RET_MODEL_LOAD_FAILED);
}

TEST_F(Qwen35WeightScaleTest, BindsFp32Scale) {
  std::unordered_map<std::string, Tensor> weights;
  const std::string weight_name = "model.layers.0.linear_attn.in_proj_qkv.weight";
  weights[weight_name].dtype = DataType::TYPE_FP8_E4M3;
  weights[weight_name + "_scale_inv"].dtype = DataType::TYPE_FP32;
  auto& weight = weights.at(weight_name);
  auto& scale = weights.at(weight_name + "_scale_inv");

  EXPECT_TRUE(loader_->BindScales(weights).OK());
  EXPECT_EQ(weight.weight_scales, &scale);
}

// ---------------------------------------------------------------------------
// FilterWeightNames routing: visual-encoder skip, MTP retention (sampling node
// only), distributed master/tail slices, pipeline layer slicing. Pure config
// logic over env + GlobalContext; no device tensors.
// ---------------------------------------------------------------------------
class Qwen35FilterWeightNamesTest : public Qwen35LoaderCpuBase {
 protected:
  void SetUp() override {
    Qwen35LoaderCpuBase::SetUp();
    SetPipeline(1, 0, false, 0, 1);
    auto cfg = std::make_shared<Qwen35Config>();
    cfg->num_layer = 2;
    model_config_ = cfg;
    Reload();
  }

  void Reload() { loader_ = std::make_shared<Qwen35WeightLoader>(model_config_, env_, context_); }

  // One name from every family FilterWeightNames can route.
  std::vector<std::string> AllNames() const {
    return {"model.visual.patch_embed.weight",
            "model.embed_tokens.weight",
            "model.language_model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.1.mlp.gate_proj.weight",
            "mtp.layers.0.self_attn.q_proj.weight",
            "mtp.fc.weight",
            "mtp.norm.weight",
            "lm_head.weight"};
  }

  std::shared_ptr<BaseModelConfig> model_config_{nullptr};
};

TEST_F(Qwen35FilterWeightNamesTest, StandaloneKeepsAllExceptVisualAndMtp) {
  // Default SetUp: world=1, MTP off. visual skipped, mtp dropped, rest kept.
  auto names = AllNames();
  loader_->FilterWeightNames(names);
  EXPECT_EQ(names, (std::vector<std::string>{"model.embed_tokens.weight", "model.language_model.embed_tokens.weight",
                                             "model.layers.0.self_attn.q_proj.weight",
                                             "model.layers.1.mlp.gate_proj.weight", "lm_head.weight"}));
}

TEST_F(Qwen35FilterWeightNamesTest, MtpKeptOnStandaloneSamplingNode) {
  // world=1 with MTP on: standalone is always the sampling node, mtp.* kept.
  SetPipeline(1, 0, true, 0, 1);
  Reload();
  auto names = AllNames();
  loader_->FilterWeightNames(names);
  EXPECT_EQ(names, (std::vector<std::string>{
                       "model.embed_tokens.weight", "model.language_model.embed_tokens.weight",
                       "model.layers.0.self_attn.q_proj.weight", "model.layers.1.mlp.gate_proj.weight",
                       "mtp.layers.0.self_attn.q_proj.weight", "mtp.fc.weight", "mtp.norm.weight", "lm_head.weight"}));
}

TEST_F(Qwen35FilterWeightNamesTest, WorkerDropsMasterOnlyWeights) {
  // world=2, rank=1 (worker + last worker): embed dropped, lm_head kept.
  SetPipeline(2, 1, false, 0, 1);
  Reload();
  auto names = AllNames();
  loader_->FilterWeightNames(names);
  EXPECT_EQ(names, (std::vector<std::string>{"model.layers.0.self_attn.q_proj.weight",
                                             "model.layers.1.mlp.gate_proj.weight", "lm_head.weight"}));
}

TEST_F(Qwen35FilterWeightNamesTest, MasterDropsTailWeights) {
  // world=2, rank=0 (master, not last worker): lm_head dropped, embed kept.
  SetPipeline(2, 0, false, 0, 1);
  Reload();
  auto names = AllNames();
  loader_->FilterWeightNames(names);
  EXPECT_EQ(names, (std::vector<std::string>{"model.embed_tokens.weight", "model.language_model.embed_tokens.weight",
                                             "model.layers.0.self_attn.q_proj.weight",
                                             "model.layers.1.mlp.gate_proj.weight"}));
}

TEST_F(Qwen35FilterWeightNamesTest, MtpDroppedOnNonSamplingWorker) {
  // world=3, rank=1 (worker but not last): even with MTP on, mtp.* dropped.
  SetPipeline(3, 1, true, 0, 1);
  Reload();
  auto names = AllNames();
  loader_->FilterWeightNames(names);
  EXPECT_EQ(names, (std::vector<std::string>{"model.layers.0.self_attn.q_proj.weight",
                                             "model.layers.1.mlp.gate_proj.weight"}));
}

TEST_F(Qwen35FilterWeightNamesTest, TailWorkerKeepsEmbedWhenTied) {
  // world=2, rank=1（采样节点）+ tie：embed 必须留，否则 tie 不出 lm_head（首前向会崩）。
  auto cfg = std::make_shared<Qwen35Config>();
  cfg->num_layer = 2;
  cfg->tie_word_embeddings = true;
  model_config_ = cfg;
  SetPipeline(2, 1, false, 0, 1);
  Reload();
  auto names = AllNames();
  loader_->FilterWeightNames(names);
  EXPECT_EQ(names, (std::vector<std::string>{"model.embed_tokens.weight", "model.language_model.embed_tokens.weight",
                                             "model.layers.0.self_attn.q_proj.weight",
                                             "model.layers.1.mlp.gate_proj.weight", "lm_head.weight"}));
}

TEST_F(Qwen35FilterWeightNamesTest, NonTailWorkerDropsEmbedEvenWhenTied) {
  // world=3, rank=1（worker 但不是尾节点）：tie 与否都删 embed，只有采样节点需要它。
  auto cfg = std::make_shared<Qwen35Config>();
  cfg->num_layer = 2;
  cfg->tie_word_embeddings = true;
  model_config_ = cfg;
  SetPipeline(3, 1, false, 0, 1);
  Reload();
  auto names = AllNames();
  loader_->FilterWeightNames(names);
  EXPECT_EQ(names, (std::vector<std::string>{"model.layers.0.self_attn.q_proj.weight",
                                             "model.layers.1.mlp.gate_proj.weight"}));
}

TEST_F(Qwen35FilterWeightNamesTest, LayerSliceDropsOutOfRangeLayers) {
  // Only layer 0 survives the [0, 0] slice; layer 1 dropped, non-layer kept.
  SetPipeline(1, 0, false, 0, 0);
  Reload();
  auto names = AllNames();
  loader_->FilterWeightNames(names);
  EXPECT_EQ(names, (std::vector<std::string>{"model.embed_tokens.weight", "model.language_model.embed_tokens.weight",
                                             "model.layers.0.self_attn.q_proj.weight", "lm_head.weight"}));
}

// ---------------------------------------------------------------------------
// MoE FilterWeightNames routing: same config logic over Qwen35MoeWeightLoader
// (构造 + FilterWeightNames 分支，与 dense 版对拍)。
// ---------------------------------------------------------------------------
class Qwen35MoeFilterWeightNamesTest : public Qwen35LoaderCpuBase {
 protected:
  void SetUp() override {
    Qwen35LoaderCpuBase::SetUp();
    SetPipeline(1, 0, false, 0, 1);
    auto cfg = std::make_shared<Qwen35MoeConfig>();
    cfg->num_layer = 2;
    cfg->moe = &cfg->moe_config;
    cfg->has_shared_experts = true;
    model_config_ = cfg;
    Reload();
  }

  void Reload() { loader_ = std::make_shared<Qwen35MoeWeightLoader>(model_config_, env_, context_); }

  std::vector<std::string> AllNames() const {
    return {"model.visual.patch_embed.weight",
            "model.embed_tokens.weight",
            "model.language_model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.1.mlp.gate_proj.weight",
            "mtp.layers.0.self_attn.q_proj.weight",
            "mtp.fc.weight",
            "mtp.norm.weight",
            "lm_head.weight"};
  }

  std::shared_ptr<BaseModelConfig> model_config_{nullptr};
};

TEST_F(Qwen35MoeFilterWeightNamesTest, StandaloneKeepsAllExceptVisualAndMtp) {
  auto names = AllNames();
  loader_->FilterWeightNames(names);
  EXPECT_EQ(names, (std::vector<std::string>{"model.embed_tokens.weight", "model.language_model.embed_tokens.weight",
                                             "model.layers.0.self_attn.q_proj.weight",
                                             "model.layers.1.mlp.gate_proj.weight", "lm_head.weight"}));
}

TEST_F(Qwen35MoeFilterWeightNamesTest, MtpKeptOnStandaloneSamplingNode) {
  SetPipeline(1, 0, true, 0, 1);
  Reload();
  auto names = AllNames();
  loader_->FilterWeightNames(names);
  EXPECT_EQ(names, (std::vector<std::string>{
                       "model.embed_tokens.weight", "model.language_model.embed_tokens.weight",
                       "model.layers.0.self_attn.q_proj.weight", "model.layers.1.mlp.gate_proj.weight",
                       "mtp.layers.0.self_attn.q_proj.weight", "mtp.fc.weight", "mtp.norm.weight", "lm_head.weight"}));
}

TEST_F(Qwen35MoeFilterWeightNamesTest, LayerSliceDropsOutOfRangeLayers) {
  // 注：MoE Filter 目前无 dense 版的 master/tail 权重分发（embed/lm_head），
  // 只保留 visual/mtp/层范围三个路由。
  SetPipeline(1, 0, false, 0, 0);
  Reload();
  auto names = AllNames();
  loader_->FilterWeightNames(names);
  EXPECT_EQ(names, (std::vector<std::string>{"model.embed_tokens.weight", "model.language_model.embed_tokens.weight",
                                             "model.layers.0.self_attn.q_proj.weight", "lm_head.weight"}));
}

// 暴露 protected 字符串工具给 CPU 测试（纯字符串逻辑，不碰 CUDA）。
class TestableQwen35WeightLoader : public Qwen35WeightLoader {
 public:
  using Qwen35WeightLoader::Qwen35WeightLoader;
  using Qwen35WeightLoader::RegisterFaLayerNormAlias;
  using Qwen35WeightLoader::RemapMtpLayers;
  using Qwen35WeightLoader::StripLanguageModelPrefix;
};

// 纯 CPU fixture：构造 env/context（无 device/nccl）。
class Qwen35LoaderCpuTest : public Qwen35LoaderCpuBase {
 protected:
  void SetUp() override {
    Qwen35LoaderCpuBase::SetUp();
    config_ = std::make_shared<Qwen35Config>();
    config_->num_layer = 8;
    test_loader_ = std::make_shared<TestableQwen35WeightLoader>(config_, env_, context_);
    moe_loader_ = std::make_shared<Qwen35MoeWeightLoader>(config_, env_, context_);
  }

  std::shared_ptr<Qwen35Config> config_;
  std::shared_ptr<TestableQwen35WeightLoader> test_loader_;
  std::shared_ptr<Qwen35MoeWeightLoader> moe_loader_;
};

// IsNormWeightName 纯字符串路由（norm shift 的判定行）。
TEST_F(Qwen35LoaderCpuTest, IsNormWeightNameRouting) {
  EXPECT_TRUE(IsNormWeightName("model.layers.0.input_layernorm.weight"));
  EXPECT_TRUE(IsNormWeightName("model.layers.0.post_attention_layernorm.weight"));
  EXPECT_TRUE(IsNormWeightName("model.layers.0.self_attn.q_norm.weight"));
  EXPECT_TRUE(IsNormWeightName("model.layers.0.self_attn.k_norm.weight"));
  EXPECT_TRUE(IsNormWeightName("model.norm.weight"));
  EXPECT_TRUE(IsNormWeightName("mtp.pre_fc_norm.weight"));
  EXPECT_TRUE(IsNormWeightName("mtp.norm.weight"));
  // 非 norm 权重不命中。
  EXPECT_FALSE(IsNormWeightName("model.layers.0.self_attn.q_proj.weight"));
  EXPECT_FALSE(IsNormWeightName("model.layers.0.mlp.gate_proj.weight"));
  EXPECT_FALSE(IsNormWeightName("model.embed_tokens.weight"));
  EXPECT_FALSE(IsNormWeightName("model.language_model.embed_tokens.weight"));
}

// StripLanguageModelPrefix / RemapMtpLayers 纯字符串逻辑。
TEST_F(Qwen35LoaderCpuTest, StripAndRemapNameRouting) {
  EXPECT_EQ(test_loader_->StripLanguageModelPrefix("model.language_model.embed_tokens.weight"),
            "model.embed_tokens.weight");
  EXPECT_EQ(test_loader_->StripLanguageModelPrefix("model.embed_tokens.weight"), "model.embed_tokens.weight");
  EXPECT_EQ(test_loader_->StripLanguageModelPrefix("lm_head.weight"), "lm_head.weight");

  // mtp.layers.0.<suffix> → model.layers.{num_layer=8}.<suffix>。
  EXPECT_EQ(test_loader_->RemapMtpLayers("mtp.layers.0.input_layernorm.weight"),
            "model.layers.8.input_layernorm.weight");
  EXPECT_EQ(test_loader_->RemapMtpLayers("model.layers.0.input_layernorm.weight"),
            "model.layers.0.input_layernorm.weight");
  EXPECT_EQ(test_loader_->RemapMtpLayers("lm_head.weight"), "lm_head.weight");
}

// 位转换（loader shift + 测试造数共用）：BF16/FP16 与 float 往返（CPU 侧回归）。
TEST_F(Qwen35LoaderCpuTest, BitConversionRoundTrip) {
  for (float v : {0.0f, 1.0f, -1.0f, 0.5f, 3.25f}) {
    EXPECT_FLOAT_EQ(Bf16BitsToFloat(FloatToBf16Bits(v)), v);
    EXPECT_FLOAT_EQ(Fp16BitsToFloat(FloatToFp16Bits(v)), v);
  }
}

// norm (w-1) → w host 还原：FP32/BF16/FP16 三分支各自 +1（CPU 侧回归）。
TEST_F(Qwen35LoaderCpuTest, AddOneToNormWeightAllDtypes) {
  Tensor fp32(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP32, {3});
  float* fp32_p = fp32.GetPtr<float>();
  fp32_p[0] = 0.5f;
  fp32_p[1] = 1.0f;
  fp32_p[2] = -2.0f;
  AddOneToRmsNormWeightInPlace(fp32);
  EXPECT_FLOAT_EQ(fp32_p[0], 1.5f);
  EXPECT_FLOAT_EQ(fp32_p[1], 2.0f);
  EXPECT_FLOAT_EQ(fp32_p[2], -1.0f);

  Tensor bf16(MemoryLocation::LOCATION_HOST, DataType::TYPE_BF16, {2});
  uint16_t* bf16_p = bf16.GetPtr<uint16_t>();
  bf16_p[0] = FloatToBf16Bits(0.5f);
  bf16_p[1] = FloatToBf16Bits(2.0f);
  AddOneToRmsNormWeightInPlace(bf16);
  EXPECT_FLOAT_EQ(Bf16BitsToFloat(bf16_p[0]), 1.5f);
  EXPECT_FLOAT_EQ(Bf16BitsToFloat(bf16_p[1]), 3.0f);

  Tensor fp16(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP16, {2});
  uint16_t* fp16_p = fp16.GetPtr<uint16_t>();
  fp16_p[0] = FloatToFp16Bits(0.25f);
  fp16_p[1] = FloatToFp16Bits(-1.0f);
  AddOneToRmsNormWeightInPlace(fp16);
  EXPECT_FLOAT_EQ(Fp16BitsToFloat(fp16_p[0]), 1.25f);
  EXPECT_FLOAT_EQ(Fp16BitsToFloat(fp16_p[1]), 0.0f);
}

// q_norm/k_norm 注册 MHA 别名（query/key_layernorm），非 norm 名不注册。
TEST_F(Qwen35LoaderCpuTest, RegisterFaLayerNormAliasRouting) {
  std::unordered_map<std::string, Tensor> weights;
  const std::string q_norm = "model.layers.0.self_attn.q_norm.weight";
  const std::string k_norm = "model.layers.0.self_attn.k_norm.weight";
  weights[q_norm] = Tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP32, {1});
  weights[k_norm] = Tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP32, {1});

  EXPECT_TRUE(test_loader_->RegisterFaLayerNormAlias(q_norm, weights));
  EXPECT_TRUE(weights.count("model.layers.0.self_attn.query_layernorm.weight") > 0);
  EXPECT_TRUE(test_loader_->RegisterFaLayerNormAlias(k_norm, weights));
  EXPECT_TRUE(weights.count("model.layers.0.self_attn.key_layernorm.weight") > 0);

  const std::string q_proj = "model.layers.0.self_attn.q_proj.weight";
  EXPECT_FALSE(test_loader_->RegisterFaLayerNormAlias(q_proj, weights));
  EXPECT_EQ(weights.count("model.layers.0.self_attn.query_layernorm.weight"), 1u);  // 不再新增
}

#ifdef ENABLE_CUDA
// ---------------------------------------------------------------------------
// MoE EP (expert parallel): rank-local expert partition + direct-store layout,
// fused 3D expert filtering, FP8 scale direct-store. ep=2 with 4 experts:
// rank0 owns [0,2), rank1 owns [2,4); moe_tensor_para_size stays 1 (no inter
// split) which matches the deployment case expert_para_size == tensor_para_size.
//
// ⚠ 这一段复用 CUDA 的设备 fixture（Qwen35LoaderTestBase 在 ENABLE_CUDA 里定义），
//   所以必须留在同一个 guard 内 —— 否则非 CUDA 构建（昆仑）编到这里会找不到基类。
//   该目标在昆仑上只跑上面的 CPU-only 段（见 CMakeLists 的 WITH_CUDA OR WITH_KUNLUN）。
// ---------------------------------------------------------------------------
class Qwen35MoeEpLoaderTest : public Qwen35LoaderTestBase {
 protected:
  void SetUp() override {
    SetUpBase();
    // Must precede loader construction: the ctor copies the runtime config.
    env_->SetExpertParallelSize(2);

    auto cfg = std::make_shared<Qwen35MoeConfig>();
    cfg->num_layer = 1;
    cfg->hidden_units = kHidden;
    cfg->moe_config.num_experts = kExperts;
    cfg->moe_config.moe_inter_size = kMoeInter;
    cfg->moe = &cfg->moe_config;
    cfg->weight_data_type = DataType::TYPE_BF16;
    model_config_ = cfg;

    loader_ = std::make_shared<Qwen35MoeWeightLoader>(model_config_, env_, context_);
  }

  void TearDown() override { TearDownBase(); }

  // Per-expert 2D BF16 weights with distinct sentinels: gate=10+e, up=20+e, down=30+e.
  void AddExpertHostWeights(std::unordered_map<std::string, Tensor>& host) {
    const std::string p = "model.layers.0.mlp.experts.";
    for (size_t e = 0; e < kExperts; ++e) {
      const std::string expert = p + std::to_string(e) + ".";
      host[expert + "gate_proj.weight"] = HostBf16({kMoeInter, kHidden}, 10.0f + e);
      host[expert + "up_proj.weight"] = HostBf16({kMoeInter, kHidden}, 20.0f + e);
      host[expert + "down_proj.weight"] = HostBf16({kHidden, kMoeInter}, 30.0f + e);
    }
    host["model.layers.0.mlp.gate.weight"] = HostBf16({kExperts, kHidden}, 1.0f);  // router
  }

  // Element offsets in the merged [E_local, 2*inter, hidden] up_gate layout.
  static size_t GateRow(size_t local_e) { return local_e * 2 * kMoeInter * kHidden; }
  static size_t UpRow(size_t local_e) { return (local_e * 2 + 1) * kMoeInter * kHidden; }
  // Element offset of expert `local_e` block start in [E_local, hidden, inter] down layout.
  static size_t DownBlock(size_t local_e) { return local_e * kHidden * kMoeInter; }

  static constexpr size_t kExperts = 4;
  static constexpr size_t kMoeInter = 32;
  static constexpr size_t kHidden = 64;

  std::shared_ptr<BaseModelConfig> model_config_{nullptr};
  std::shared_ptr<Qwen35MoeWeightLoader> loader_{nullptr};
};

TEST_F(Qwen35MoeEpLoaderTest, Rank0StoresLowerExpertHalfDirectly) {
  std::unordered_map<std::string, Tensor> host_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;
  AddExpertHostWeights(host_weights);

  ASSERT_TRUE(loader_->ProcessModelWeights(host_weights, 0, device_weights_, left_host_weights).OK());

  const std::string p = "model.layers.0.mlp.experts.";
  const Tensor& up_gate = device_weights_.at(p + "up_gate_proj.weight");
  ASSERT_EQ(up_gate.shape, (std::vector<size_t>{2, 2 * kMoeInter, kHidden}));
  // [gate|up] row order per local expert; local idx = global idx (rank0 starts at 0).
  EXPECT_FLOAT_EQ(ReadBf16(up_gate, GateRow(0)), 10.0f);
  EXPECT_FLOAT_EQ(ReadBf16(up_gate, GateRow(0) + (kMoeInter - 1) * kHidden), 10.0f);
  EXPECT_FLOAT_EQ(ReadBf16(up_gate, UpRow(0)), 20.0f);
  EXPECT_FLOAT_EQ(ReadBf16(up_gate, GateRow(1)), 11.0f);
  EXPECT_FLOAT_EQ(ReadBf16(up_gate, UpRow(1)), 21.0f);

  const Tensor& down = device_weights_.at(p + "down_proj.weight");
  ASSERT_EQ(down.shape, (std::vector<size_t>{2, kHidden, kMoeInter}));
  EXPECT_FLOAT_EQ(ReadBf16(down, DownBlock(0)), 30.0f);
  EXPECT_FLOAT_EQ(ReadBf16(down, DownBlock(1)), 31.0f);

  // Per-expert keys are consumed; non-local experts are skipped, not left behind.
  EXPECT_EQ(device_weights_.find(p + "0.gate_proj.weight"), device_weights_.end());
  EXPECT_EQ(device_weights_.find(p + "2.gate_proj.weight"), device_weights_.end());
  EXPECT_TRUE(left_host_weights.empty());

  // ep>1 stores the expert_map placeholder (empty without EPLB config).
  EXPECT_NE(device_weights_.find("expert_map"), device_weights_.end());

  // Router gate replicated as-is.
  ASSERT_EQ(device_weights_.at("model.layers.0.mlp.gate.weight").shape,
            (std::vector<size_t>{kExperts, kHidden}));
}

TEST_F(Qwen35MoeEpLoaderTest, Rank1StoresUpperExpertHalf) {
  std::unordered_map<std::string, Tensor> host_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;
  AddExpertHostWeights(host_weights);

  std::unordered_map<std::string, Tensor> rank1_weights;
  ASSERT_TRUE(loader_->ProcessModelWeights(host_weights, 1, rank1_weights, left_host_weights).OK());

  const std::string p = "model.layers.0.mlp.experts.";
  const Tensor& up_gate = rank1_weights.at(p + "up_gate_proj.weight");
  ASSERT_EQ(up_gate.shape, (std::vector<size_t>{2, 2 * kMoeInter, kHidden}));
  // Local idx 0/1 hold global experts 2/3.
  EXPECT_FLOAT_EQ(ReadBf16(up_gate, GateRow(0)), 12.0f);
  EXPECT_FLOAT_EQ(ReadBf16(up_gate, UpRow(0)), 22.0f);
  EXPECT_FLOAT_EQ(ReadBf16(up_gate, GateRow(1)), 13.0f);
  EXPECT_FLOAT_EQ(ReadBf16(up_gate, UpRow(1)), 23.0f);

  const Tensor& down = rank1_weights.at(p + "down_proj.weight");
  EXPECT_FLOAT_EQ(ReadBf16(down, DownBlock(0)), 32.0f);
  EXPECT_FLOAT_EQ(ReadBf16(down, DownBlock(1)), 33.0f);
}

TEST_F(Qwen35MoeEpLoaderTest, Fused3DStoresLocalExpertsOnly) {
  // Fused checkpoint keys carry no ".weight" suffix (the loader appends it on store).
  Tensor fused_gate_up(MemoryLocation::LOCATION_HOST, DataType::TYPE_BF16, {kExperts, 2 * kMoeInter, kHidden});
  Tensor fused_down(MemoryLocation::LOCATION_HOST, DataType::TYPE_BF16, {kExperts, kHidden, kMoeInter});
  for (size_t e = 0; e < kExperts; ++e) {
    auto* gu = reinterpret_cast<uint16_t*>(fused_gate_up.GetPtr<void>()) + e * 2 * kMoeInter * kHidden;
    std::fill_n(gu, kMoeInter * kHidden, FloatToBf16Bits(10.0f + e));
    std::fill_n(gu + kMoeInter * kHidden, kMoeInter * kHidden, FloatToBf16Bits(20.0f + e));
    std::fill_n(reinterpret_cast<uint16_t*>(fused_down.GetPtr<void>()) + e * kHidden * kMoeInter,
                kHidden * kMoeInter, FloatToBf16Bits(30.0f + e));
  }
  std::unordered_map<std::string, Tensor> host_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;
  host_weights["model.layers.0.mlp.experts.gate_up_proj"] = std::move(fused_gate_up);
  host_weights["model.layers.0.mlp.experts.down_proj"] = std::move(fused_down);

  ASSERT_TRUE(loader_->ProcessModelWeights(host_weights, 0, device_weights_, left_host_weights).OK());

  const std::string p = "model.layers.0.mlp.experts.";
  const Tensor& up_gate = device_weights_.at(p + "up_gate_proj.weight");
  ASSERT_EQ(up_gate.shape, (std::vector<size_t>{2, 2 * kMoeInter, kHidden}));
  EXPECT_FLOAT_EQ(ReadBf16(up_gate, GateRow(0)), 10.0f);
  EXPECT_FLOAT_EQ(ReadBf16(up_gate, UpRow(0)), 20.0f);
  EXPECT_FLOAT_EQ(ReadBf16(up_gate, GateRow(1)), 11.0f);
  EXPECT_FLOAT_EQ(ReadBf16(up_gate, UpRow(1)), 21.0f);

  const Tensor& down = device_weights_.at(p + "down_proj.weight");
  ASSERT_EQ(down.shape, (std::vector<size_t>{2, kHidden, kMoeInter}));
  EXPECT_FLOAT_EQ(ReadBf16(down, DownBlock(0)), 30.0f);
  EXPECT_FLOAT_EQ(ReadBf16(down, DownBlock(1)), 31.0f);
}

// EP + block-FP8: weights and per-expert block scales are direct-stored by moe_tp
// (no inter split here), then bound by BindFp8WeightScales after the FP32 cast.
class Qwen35MoeEpFp8LoaderTest : public Qwen35MoeEpLoaderTest {
 protected:
  void SetUp() override {
    SetUpBase();
    env_->SetExpertParallelSize(2);

    auto cfg = std::make_shared<Qwen35MoeConfig>();
    cfg->num_layer = 1;
    cfg->hidden_units = kHidden;
    cfg->moe_config.num_experts = kExperts;
    cfg->moe_config.moe_inter_size = kMoeInter;
    cfg->moe = &cfg->moe_config;
    cfg->weight_data_type = DataType::TYPE_BF16;
    cfg->quant = &cfg->quant_config;
    cfg->quant_config.method = QUANT_BLOCK_FP8_E4M3;
    cfg->quant_config.is_fp8_blockwise = true;
    cfg->quant_config.weight_block_size = {kBlock, kBlock};
    model_config_ = cfg;

    loader_ = std::make_shared<Qwen35MoeWeightLoader>(model_config_, env_, context_);
  }

  // Same sentinel scheme as Qwen35MoeExpertsFp8LoaderTest, with 4 experts.
  void AddFp8ExpertHostWeights(std::unordered_map<std::string, Tensor>& host) {
    const std::string p = "model.layers.0.mlp.experts.";
    const size_t scale_cols = kHidden / kBlock;
    for (size_t e = 0; e < kExperts; ++e) {
      const std::string expert = p + std::to_string(e) + ".";
      for (const char* proj : {"gate_proj", "up_proj"}) {
        host[expert + proj + ".weight"] =
            Tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP8_E4M3, {kMoeInter, kHidden});
        host[expert + proj + ".weight_scale_inv"] =
            Tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_BF16, {kMoeInter / kBlock, scale_cols});
        const uint8_t tag = static_cast<uint8_t>(0x10 * (e + 1) + (proj == std::string("gate_proj") ? 1 : 2));
        std::memset(host[expert + proj + ".weight"].GetPtr<void>(), tag, kMoeInter * kHidden);
        auto* scale = host[expert + proj + ".weight_scale_inv"].GetPtr<bfloat16>();
        for (size_t row = 0; row < kMoeInter / kBlock; ++row) {
          std::fill_n(scale + row * scale_cols, scale_cols, bfloat16(static_cast<float>(10 * e + row + 1)));
        }
      }
      host[expert + "down_proj.weight"] =
          Tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP8_E4M3, {kHidden, kMoeInter});
      host[expert + "down_proj.weight_scale_inv"] =
          Tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_BF16, {kHidden / kBlock, kMoeInter / kBlock});
      std::memset(host[expert + "down_proj.weight"].GetPtr<void>(), 0x80 + e, kHidden * kMoeInter);
      std::fill_n(host[expert + "down_proj.weight_scale_inv"].GetPtr<bfloat16>(),
                  (kHidden / kBlock) * (kMoeInter / kBlock), bfloat16(static_cast<float>(7 + e)));
    }
  }

  static constexpr size_t kMoeInter = 256;  // 2 scale rows per block-aligned proj
  static constexpr size_t kHidden = 256;
  static constexpr size_t kBlock = 128;
};

TEST_F(Qwen35MoeEpFp8LoaderTest, Rank0DirectStoresWeightsAndScales) {
  std::unordered_map<std::string, Tensor> host_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;
  AddFp8ExpertHostWeights(host_weights);

  ASSERT_TRUE(loader_->ProcessModelWeights(host_weights, 0, device_weights_, left_host_weights).OK());
  ASSERT_TRUE(loader_->PostProcessModelWeights(device_weights_, 0).OK());

  const std::string p = "model.layers.0.mlp.experts.";
  const Tensor& up_gate = device_weights_.at(p + "up_gate_proj.weight");
  const Tensor& down = device_weights_.at(p + "down_proj.weight");
  const Tensor& up_gate_scale = device_weights_.at(p + "up_gate_proj.weight_scale_inv");
  const Tensor& down_scale = device_weights_.at(p + "down_proj.weight_scale_inv");

  // Local-expert 3D shapes (2 of 4 experts on rank0), full inter (moe_tp=1).
  ASSERT_EQ(up_gate.shape, (std::vector<size_t>{2, 2 * kMoeInter, kHidden}));
  ASSERT_EQ(down.shape, (std::vector<size_t>{2, kHidden, kMoeInter}));
  EXPECT_EQ(up_gate.dtype, DataType::TYPE_FP8_E4M3);

  // Byte sentinels: local experts 0/1 = global experts 0/1, [gate|up] order.
  EXPECT_EQ(ReadDevice<uint8_t>(up_gate, 0), 0x11);
  EXPECT_EQ(ReadDevice<uint8_t>(up_gate, kMoeInter * kHidden), 0x12);
  EXPECT_EQ(ReadDevice<uint8_t>(up_gate, 2 * kMoeInter * kHidden), 0x21);
  EXPECT_EQ(ReadDevice<uint8_t>(down, 0), 0x80);
  EXPECT_EQ(ReadDevice<uint8_t>(down, kHidden * kMoeInter), 0x81);

  // Scales direct-stored in weight order (gate rows before up rows), then cast
  // to FP32 by PostProcess and bound to the weights by name convention.
  const size_t scale_cols = kHidden / kBlock;
  EXPECT_EQ(up_gate_scale.dtype, DataType::TYPE_FP32);
  ASSERT_EQ(up_gate_scale.shape, (std::vector<size_t>{2, 2 * kMoeInter / kBlock, scale_cols}));
  EXPECT_FLOAT_EQ(ReadDevice<float>(up_gate_scale, 0), 1.0f);                // e0 gate row0
  EXPECT_FLOAT_EQ(ReadDevice<float>(up_gate_scale, scale_cols), 2.0f);       // e0 gate row1
  EXPECT_FLOAT_EQ(ReadDevice<float>(up_gate_scale, 2 * scale_cols), 1.0f);   // e0 up row0
  EXPECT_FLOAT_EQ(ReadDevice<float>(up_gate_scale, 4 * scale_cols), 11.0f);  // e1 gate row0
  EXPECT_EQ(down_scale.dtype, DataType::TYPE_FP32);
  EXPECT_FLOAT_EQ(ReadDevice<float>(down_scale, 0), 7.0f);
  EXPECT_FLOAT_EQ(ReadDevice<float>(down_scale, 4), 8.0f);
  EXPECT_EQ(up_gate.weight_scales, &up_gate_scale);
  EXPECT_EQ(down.weight_scales, &down_scale);

  // Per-expert scale keys must not linger (ProcessCommonWeights hands them to
  // the EP expert branch instead of TP-splitting them).
  EXPECT_EQ(device_weights_.find(p + "0.gate_proj.weight_scale_inv"), device_weights_.end());
  EXPECT_EQ(device_weights_.find(p + "3.down_proj.weight_scale_inv"), device_weights_.end());
}

#endif  // ENABLE_CUDA

namespace ksana_llm {
TEST(Qwen35LoaderFormatTest, Int8ChannelScalesFollowMatrixAndExpertOutputChannels) {
  Tensor weight, scales;
  weight.dtype = TYPE_INT8;
  scales.dtype = TYPE_FP32;
  for (const auto& shape : std::vector<std::vector<size_t>>{{8, 16}, {4, 8, 16}}) {
    weight.shape = shape;
    scales.shape = shape;
    scales.shape.back() = 1;
    EXPECT_TRUE(HasValidQwenInt8ChannelScales(weight, scales));
    scales.shape.back() = 2;
    EXPECT_FALSE(HasValidQwenInt8ChannelScales(weight, scales));
    scales.shape.back() = 1;
    weight.shape.back() = 0;
    EXPECT_FALSE(HasValidQwenInt8ChannelScales(weight, scales));
  }
}
}  // namespace ksana_llm
