/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <string>

#include "cache_manager/cache_layout/gdn_block_layout.h"
#include "kernels/nvidia/triton_wrapper.h"
#include "models/base/fake_weight_for_test.h"
#include "models/qwen3_5/qwen3_5_test_helper.h"
#include "models/qwen3_5_moe/qwen3_5_moe_model.h"
#include "utils/singleton.h"

namespace ksana_llm {

// Fake weights for a Qwen3.5-MoE backbone: base layers + MoE FFN experts, plus
// the GDN linear-attention projections that the hybrid backbone needs. Lets the
// MoE forward path run on hardware without the real checkpoint.
class FakeQwen3_5MoeWeight : public FakeWeight {
 public:
  FakeQwen3_5MoeWeight(const BaseModelConfig& model_config, const RuntimeConfig& runtime_config, int rank)
      : FakeWeight(rank) {
    MergeWeight(std::make_shared<FakeBaseLayersWeight>(model_config, runtime_config, rank));
    MergeWeight(std::make_shared<FakeMoeLayersWeight>(model_config, runtime_config, rank, true));
    CreateLinearAttnWeights(model_config, runtime_config);
    CreateFullAttnWeights(model_config);
  }

 private:
  // GDN (linear-attention) per-layer projections, mirroring the tensor names and
  // shapes the real Qwen3.5 loader produces.
  void CreateLinearAttnWeights(const BaseModelConfig& model_config, const RuntimeConfig& runtime_config) {
    const GdnConfig& gdn = *model_config.gdn;
    const int tp = static_cast<int>(runtime_config.parallel_basic_config.tensor_parallel_size);
    const int num_key_heads = std::max(gdn.num_key_heads / tp, 1);
    const int num_value_heads = std::max(gdn.num_value_heads / tp, 1);
    const int head_k_dim = gdn.head_k_dim;
    const int head_v_dim = gdn.head_v_dim;
    const int conv_kernel_size = gdn.conv_kernel_dim;

    const size_t hidden = model_config.hidden_units;
    const size_t key_dim = static_cast<size_t>(num_key_heads * head_k_dim);
    const size_t value_dim = static_cast<size_t>(num_value_heads * head_v_dim);
    const size_t conv_dim = key_dim * 2 + value_dim;
    const DataType dtype = model_config.weight_data_type;
    const auto location = MemoryLocation::LOCATION_DEVICE;

    for (uint32_t layer_idx = 0; layer_idx < model_config.num_layer; ++layer_idx) {
      const std::string prefix = fmt::format("model.layers.{}.linear_attn.", layer_idx);
      // MatMulLayer 以 weight.shape[1] 为输出维（[in, out]）；conv1d/A_log/dt_bias/norm
      // 不走 MatMulLayer，保持 HF 原布局。
      CreateWeight(prefix + "in_proj_qkv.weight", {hidden, conv_dim}, dtype, location);
      CreateWeight(prefix + "in_proj_z.weight", {hidden, value_dim}, dtype, location);
      CreateWeight(prefix + "in_proj_b.weight", {hidden, static_cast<size_t>(num_value_heads)}, dtype, location);
      CreateWeight(prefix + "in_proj_a.weight", {hidden, static_cast<size_t>(num_value_heads)}, dtype, location);
      // 真实 loader 把 b+a 合并为 in_proj_ba（b 在前）；fake 绕过 loader，需直接建融合权重。
      CreateWeight(prefix + "in_proj_ba.weight", {hidden, 2 * static_cast<size_t>(num_value_heads)}, dtype, location);
      CreateWeight(prefix + "conv1d.weight", {conv_dim, 1, static_cast<size_t>(conv_kernel_size)}, dtype, location);
      CreateWeight(prefix + "A_log", {static_cast<size_t>(num_value_heads)}, TYPE_FP32, location);
      CreateWeight(prefix + "dt_bias", {static_cast<size_t>(num_value_heads)}, TYPE_FP32, location);
      CreateWeight(prefix + "norm.weight", {static_cast<size_t>(head_v_dim)}, dtype, location);
      CreateWeight(prefix + "out_proj.weight", {value_dim, hidden}, dtype, location);
    }
  }

  // Builds the post-fusion FA weight layout the model actually consumes (the real loader fuses q/k/v
  // and splits out attn_gate in PostProcessFaLayer; fake weights bypass it, so build the fused product
  // directly). Only full_attention ('F') layers are built; GDN layers are skipped.
  void CreateFullAttnWeights(const BaseModelConfig& model_config) {
    const size_t hidden = model_config.hidden_units;
    const size_t head_dim = model_config.size_per_head;
    const size_t num_heads = model_config.head_num;
    const size_t num_kv_heads = model_config.num_key_value_heads;
    const size_t q_dim = num_heads * head_dim;
    const size_t qkv_dim = (num_heads + 2 * num_kv_heads) * head_dim;
    const DataType dtype = model_config.weight_data_type;
    const auto location = MemoryLocation::LOCATION_DEVICE;

    for (uint32_t layer_idx = 0; layer_idx < model_config.num_layer; ++layer_idx) {
      const bool is_full_attn = model_config.gdn->IsFullAttentionLayer(layer_idx);
      if (!is_full_attn) {
        continue;
      }
      const std::string prefix = fmt::format("model.layers.{}.self_attn.", layer_idx);
      // MatMulLayer (FA path) uses weight as [in, out] (N = weight.shape[1]),
      // so out_features go in shape[1] — the transpose of the GDN [out, in] convention.
      CreateWeight(prefix + "query_key_value.weight", {hidden, qkv_dim}, dtype, location);
      CreateWeight(prefix + "attn_gate.weight", {hidden, q_dim}, dtype, location);
      CreateWeight(prefix + "o_proj.weight", {q_dim, hidden}, dtype, location);
      CreateWeight(prefix + "query_layernorm.weight", {head_dim}, dtype, location);
      CreateWeight(prefix + "key_layernorm.weight", {head_dim}, dtype, location);
    }
  }
};

class Qwen3_5MoeTest : public Qwen3_5TestBase {};

TEST_F(Qwen3_5MoeTest, ForwardTest) {
#ifndef ENABLE_CUDA
  GTEST_SKIP() << "CUDA is disabled.";
#else
  // GDN cubin 预生成（dense ForwardTest 同款）：本测试几何 H_key=16, HV=16,
  // D=8192。单跑本测试（无 dense 先行生成缓存）时惰性 ensure 需要生成器。
  if (!EnsureGdnCubinsForTest(16, 16, 8192)) {
    GTEST_SKIP() << "GDN cubin ensure failed (triton not available); skipping.";
  }
  // 虚拟模型几何：FakeWeight 供数，仅需 config.json 驱动 parser 建几何 + MoE 超参。
  const std::string model_dir = WriteVirtualModelConfig(R"JSON({
    "architectures": ["Qwen3_5MoeForConditionalGeneration"],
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
    "model_type": "qwen3_5_moe",
    "num_attention_heads": 32,
    "num_key_value_heads": 2,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "num_hidden_layers": 4,
    "partial_rotary_factor": 0.25,
    "rms_norm_eps": 1e-06,
    "vocab_size": 128,
    "torch_dtype": "bfloat16"
  })JSON");
  const std::string config_path = WriteTestYaml(model_dir);
  // MoE kernel canary：tiny config（E=256, top_k=8）走 GetFusedMoeConfig 的
  // fallback 分支（M <= E → BLOCK 16/32/64, GROUP 1, top_k_8）。该 cubin 由 build
  // 期 fused_moe creator 生成；个别 CI 机器生成 job 缺失/被跳过时优雅 skip
  // 而不是 forward 中途 throw（与 gdn_kernel_launch_test 的 canary 同款）。
  {
    const std::string kMoeCanary =
        "fused_moe_kernel_group_n_0_group_k_0_BLOCK_SIZE_M_16_BLOCK_SIZE_N_32_BLOCK_SIZE_K_64_GROUP_SIZE_M_1_"
        "MUL_ROUTED_WEIGHT_False_top_k_8_compute_type_BF16_use_fp8_w8a8_False_use_int8_w8a16_False_even_Ks_"
        "True.cubin";
    bool found = false;
    const std::string kernels_dir = Singleton<TritonWrapper>::GetInstance()->GetKernelsDir();
    for (const auto& entry : std::filesystem::directory_iterator(kernels_dir)) {
      std::error_code ec;
      if (!entry.is_directory(ec) || ec) continue;
      const std::string dir_name = entry.path().filename().string();
      if (dir_name == "md5_sum" || (!dir_name.empty() && dir_name.front() == '.')) continue;
      if (std::filesystem::exists(entry.path() / kMoeCanary)) {
        found = true;
        break;
      }
    }
    if (!found) {
      GTEST_SKIP() << "fused_moe top_k_8 cubin not found under " << kernels_dir
                   << " (build-time fused_moe creator did not run on this machine)";
    }
  }
  InitializeTestEnvironment(model_dir, config_path);

  auto weight = std::make_shared<FakeQwen3_5MoeWeight>(*model_config, runtime_config, 0);
  RunForward<Qwen3_5MoeModel>(weight);
#endif
}

}  // namespace ksana_llm
