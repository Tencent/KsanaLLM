/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once

#include <algorithm>
#include <cstdint>
#include <filesystem>  // NOLINT
#include <memory>
#include <string>

#ifdef ENABLE_CUDA
#  include <cuda_runtime.h>

#  include "kernels/nvidia/gdn_kernel_wrapper.h"
#endif

#include "kernels/nvidia/triton_wrapper.h"
#include "models/base/fake_weight_for_test.h"
#include "models/qwen3_5/qwen3_5_test_helper.h"
#include "models/qwen4_exp/qwen4_exp_model.h"
#include "utils/singleton.h"

namespace ksana_llm {

// Virtual geometry, kept in lockstep with the config.json below.
//
// The hyper-connection shape is NOT free: the fused Mix fast path resolves a
// pre-built AOT cubin keyed on (hc, hs, lowrank), and the build only ships the
// production language-layer cube _hc_mix_persistent_kernel_HC_4_HS_2560_LOWRANK_320.
// Any other shape either falls back to the unfused cublas path (losing the fast
// path from coverage) or throws at the first Mix. So the fake model uses the
// production hc geometry verbatim: hc*hs = 4*2560 = 10240, %2048 == 0.
constexpr uint32_t kHc = 4;
constexpr uint32_t kHcLowrank = 320;
constexpr uint32_t kNumLayers = 4;

#ifdef ENABLE_CUDA
// Match the virtual model's geometry against the build-time GDN cubins.
inline Status CheckQwen4ExpGdnKernels() {
  GdnKernelDims dims;
  dims.num_key_heads = 16;
  dims.num_value_heads = 16;
  dims.head_k = 128;
  dims.head_v = 128;
  dims.conv_kernel_size = 4;
  dims.chunk_size = kGdnChunkSize;
  dims.conv_state_len = 3;
  dims.state_versions = 1;
  return CheckGdnKernelsAvailable(dims);
}
#endif

// Fused MoE cube the tiny config resolves to via GetFusedMoeConfig's
// M <= num_experts fallback (see qwen3_5_moe_test.cpp, same canary).
// NOTE: continuation lines are flush-left to satisfy cpplint whitespace/indent_namespace.
constexpr char kFusedMoeCanary[] =
"fused_moe_kernel_group_n_0_group_k_0_BLOCK_SIZE_M_16_BLOCK_SIZE_N_32_BLOCK_SIZE_K_64_GROUP_SIZE_M_1_"
"MUL_ROUTED_WEIGHT_False_top_k_8_compute_type_BF16_use_fp8_w8a8_False_use_int8_w8a16_False_even_Ks_"
"True.cubin";

constexpr char kHcMixStem[] = "_hc_mix_persistent_kernel_HC_4_HS_2560_LOWRANK_320";

// PLE ngram-hash triton AOT kernel（ple_ngram_hash_triton.py；单个变体，无
// constexpr key，见 TritonWrapper::InvokePleNgramHash）。
constexpr char kPleNgramHashStem[] = "_qwen4_ngram_hash_kernel";

// 虚拟 config 里 ple_layer_ids 的值是 HF 1-based，模型侧 -1 后为 HF 层 1。
constexpr uint32_t kPleLayerIdx = 1;

inline bool HasFusedMoeCanary() {
  const std::string kernels_dir = Singleton<TritonWrapper>::GetInstance()->GetKernelsDir();
  for (const auto& entry : std::filesystem::directory_iterator(kernels_dir)) {
    std::error_code ec;
    if (!entry.is_directory(ec) || ec) continue;
    const std::string dir_name = entry.path().filename().string();
    if (dir_name == "md5_sum" || (!dir_name.empty() && dir_name.front() == '.')) continue;
    if (std::filesystem::exists(entry.path() / kFusedMoeCanary)) {
      return true;
    }
  }
  return false;
}



// Fake weights for a Qwen4-Exp backbone. The decoder layer is Qwen3.5-MoE's
// (GDN linear attention / dense-MHA full attention + routed+shared MoE) wrapped
// in two hyper-connection banks, so the MoE test's weight set carries over
// verbatim and only the bank weights are new: per-layer attn/mlp hyper
// connections plus the model-level tail mixer that squeezes the bank into the
// (normless) lm_head input. These backbone configs leave QSA out (no
// indexer_n_heads); qwen4_exp_qsa_test.cpp covers QSA allocation and metadata
// separately. The FA layers here stay on the dense MHA path; the PLE
// weight set is built on demand, only when the config lights up ple_layer_ids.
class FakeQwen4ExpWeight : public FakeWeight {
 public:
  FakeQwen4ExpWeight(const BaseModelConfig& model_config, const RuntimeConfig& runtime_config, int rank)
      : FakeWeight(rank) {
    MergeWeight(std::make_shared<FakeBaseLayersWeight>(model_config, runtime_config, rank));
    MergeWeight(std::make_shared<FakeMoeLayersWeight>(model_config, runtime_config, rank, /*use_shared_moe=*/true));
    CreateLinearAttnWeights(model_config, runtime_config);
    CreateFullAttnWeights(model_config);
    CreateHyperConnectionWeights(model_config);
    CreatePleWeights(model_config);
  }

 private:
  // GDN (linear-attention) per-layer projections: identical names/shapes to the
  // real Qwen3.5 loader output (see qwen3_5_moe_test.cpp).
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
      CreateWeight(prefix + "in_proj_ba.weight", {hidden, 2 * static_cast<size_t>(num_value_heads)}, dtype, location);
      CreateWeight(prefix + "conv1d.weight", {conv_dim, 1, static_cast<size_t>(conv_kernel_size)}, dtype, location);
      CreateWeight(prefix + "A_log", {static_cast<size_t>(num_value_heads)}, TYPE_FP32, location);
      CreateWeight(prefix + "dt_bias", {static_cast<size_t>(num_value_heads)}, TYPE_FP32, location);
      CreateWeight(prefix + "norm.weight", {static_cast<size_t>(head_v_dim)}, dtype, location);
      CreateWeight(prefix + "out_proj.weight", {value_dim, hidden}, dtype, location);
    }
  }

  // Post-fusion FA layout the model consumes (the real loader fuses q/k/v and
  // splits out attn_gate in PostProcessFaLayer). Qwen4ExpDecoderLayer builds a
  // plain MultiHeadAttention on FA layers when QSA is disabled, so this is
  // byte-for-byte the Qwen3.5-MoE set.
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
      if (!model_config.gdn->IsFullAttentionLayer(layer_idx)) {
        continue;
      }
      const std::string prefix = fmt::format("model.layers.{}.self_attn.", layer_idx);
      CreateWeight(prefix + "query_key_value.weight", {hidden, qkv_dim}, dtype, location);
      CreateWeight(prefix + "attn_gate.weight", {hidden, q_dim}, dtype, location);
      CreateWeight(prefix + "o_proj.weight", {q_dim, hidden}, dtype, location);
      CreateWeight(prefix + "query_layernorm.weight", {head_dim}, dtype, location);
      CreateWeight(prefix + "key_layernorm.weight", {head_dim}, dtype, location);
    }
  }

  // Hyper-connection (Gated Residual) weights, replicated per rank and consumed
  // raw by HyperConnectionLayer — not by a MatMulLayer — so the shapes follow the
  // sglang `F.linear(x, w)` convention the layer documents:
  //   Mix:     normed [R, hc*hs] @ w_down [lowrank, hc*hs].T -> [R, lowrank]
  //            -> w_up [hc*hs, lowrank].T                    -> [R, hc*hs]
  //   Combine: normed [R, hc*hs] @ inject [hc, hc*hs].T      -> [R, hc]
  // `hc_norm.weight` is the per-branch grouped Gemma norm weight [hc*hs].
  void CreateHyperConnectionWeights(const BaseModelConfig& model_config) {
    const auto* qwen4_config = dynamic_cast<const Qwen4ExpConfig*>(&model_config);
    KLLM_CHECK_WITH_INFO(qwen4_config != nullptr, "FakeQwen4ExpWeight requires a Qwen4ExpConfig");
    // 从 parser 结果取，而不是重复 kHc/kHcLowrank 常量：config.json 与 AOT cube 的
    // 几何一旦漂移，这里立刻失败，而不是等到 InvokeHcMix 找不到 cubin 才报错。
    const uint32_t hc = qwen4_config->hyper_connection_config.hc_count;
    const uint32_t lowrank = qwen4_config->hyper_connection_config.hc_lowrank;
    KLLM_CHECK_WITH_INFO(hc == kHc && lowrank == kHcLowrank,
                         fmt::format("virtual config hc geometry ({}/{}) must match the AOT hc_mix cube ({}/{})",
                                     hc, lowrank, kHc, kHcLowrank));

    const size_t hidden = model_config.hidden_units;
    const size_t row_size = static_cast<size_t>(hc) * hidden;
    const DataType dtype = model_config.weight_data_type;
    const auto location = MemoryLocation::LOCATION_DEVICE;

    auto create_bank = [&](const std::string& prefix, bool with_inject) {
      CreateWeight(prefix + "hc_norm.weight", {row_size}, dtype, location);
      CreateWeight(prefix + "input_mix_weight_down.weight", {static_cast<size_t>(lowrank), row_size}, dtype, location);
      CreateWeight(prefix + "input_mix_weight_up.weight", {row_size, static_cast<size_t>(lowrank)}, dtype, location);
      if (with_inject) {
        CreateWeight(prefix + "block_inject_weight.weight", {static_cast<size_t>(hc), row_size}, dtype, location);
      }
    };

    for (uint32_t layer_idx = 0; layer_idx < model_config.num_layer; ++layer_idx) {
      create_bank(fmt::format("model.layers.{}.attn_hyper_connection.", layer_idx), /*with_inject=*/true);
      create_bank(fmt::format("model.layers.{}.mlp_hyper_connection.", layer_idx), /*with_inject=*/true);
    }
    // Model-level tail gate: Mix-only (no block_inject_weight), squeezes the last
    // layer's bank into the lm_head input. Only built on the sampling node.
    create_bank("model.hyper_connection_mixer.", /*with_inject=*/false);
  }

  // PLE (ngram embedding) weights, created only when the config lights up
  // ple_layer_ids — otherwise Qwen4ExpModel builds no PleLayer and binds nothing.
  // Shapes are the real checkpoint's (model.language_model.layers.1.ple.*) AFTER
  // the loader's PostProcess:
  //   key_proj   [10240, 2560] -> [2560, 10240]  (MatMulLayer reads [k, n])
  //   value_proj [2560, 2560]  -> [2560, 2560]   (square still transposed)
  //   conv1d     [10240, 1, 4] -> [10240, 4]     (depthwise, [channels, kernel])
  // The ngram table is the fp8 row-partitioned slice a rank owns; the test does
  // not assert values, so a small table is enough (the hash kernel's ids come
  // from the checkpoint's own vocab/offset layout, land outside this slice, and
  // ple_gather_rows_fp8 writes zeros for out-of-range ids).
  void CreatePleWeights(const BaseModelConfig& model_config) {
    const auto* qwen4_config = dynamic_cast<const Qwen4ExpConfig*>(&model_config);
    KLLM_CHECK_WITH_INFO(qwen4_config != nullptr, "FakeQwen4ExpWeight requires a Qwen4ExpConfig");
    const auto& ple_cfg = qwen4_config->ple_config;
    if (ple_cfg.layer_ids.empty()) {
      return;
    }
    // ple_layer_ids 是 HF 1-based；模型侧同样 -1（Qwen4ExpModel::ple_layer_ids_zero_based_）。
    KLLM_CHECK_WITH_INFO(ple_cfg.layer_ids.size() == 1 && ple_cfg.layer_ids.front() > 0,
                         "virtual config must carry exactly one 1-based ple_layer_ids entry");
    const uint32_t layer_idx = ple_cfg.layer_ids.front() - 1u;

    // PLE kernels hard-code the production geometry (kPleConvChannels=10240,
    // kPleEmbedCols=160, kPleEmbedDim=2560 in ple_kernels.h) with no runtime
    // check, so the virtual geometry has to match it — same lockstep rule as the
    // hc_mix AOT cube above.
    const size_t hidden = model_config.hidden_units;
    const size_t row_size = static_cast<size_t>(kHc) * hidden;
    const DataType dtype = model_config.weight_data_type;
    const auto location = MemoryLocation::LOCATION_DEVICE;

    const std::string prefix = fmt::format("model.layers.{}.ple.", layer_idx);
    const std::string emb = prefix + "ple_embedding.";
    CreateWeight(emb + "ngram_embedding.weight", {512, 160}, DataType::TYPE_FP8_E4M3, location);
    CreateWeight(emb + "ngram_embedding.weight_scale", {1}, dtype, location);
    // ngram 元数据：hash kernel 逐头读，长度必须 == ngram_size / ngram_heads。
    CreateWeight(emb + "layer_multipliers", {static_cast<size_t>(ple_cfg.ngram_size)}, DataType::TYPE_INT64, location);
    CreateWeight(emb + "ngram_heads_vocab_sizes", {static_cast<size_t>(ple_cfg.ngram_heads)}, DataType::TYPE_INT64,
                 location);
    CreateWeight(emb + "ngram_heads_offsets", {static_cast<size_t>(ple_cfg.ngram_heads)}, DataType::TYPE_INT64,
                 location);
    CreateWeight(prefix + "key_proj.weight", {hidden, row_size}, dtype, location);
    CreateWeight(prefix + "value_proj.weight", {hidden, hidden}, dtype, location);
    CreateWeight(prefix + "norm_key.weight", {row_size}, dtype, location);
    CreateWeight(prefix + "norm_query.weight", {row_size}, dtype, location);
    CreateWeight(prefix + "norm_conv.weight", {row_size}, dtype, location);
    CreateWeight(prefix + "conv1d.weight", {row_size, static_cast<size_t>(ple_cfg.ple_conv_kernel_size)}, dtype,
                 location);
  }
};

class Qwen4ExpTest : public Qwen35TestBase {
 protected:
  void SetUp() override {
    Qwen35TestBase::SetUp();
#ifdef ENABLE_CUDA
    // Check before optional kernel skips so CI's GPU probe cannot classify
    // these forward tests as CPU-only when a build lacks an AOT artifact.
    int device_count = 0;
    const cudaError_t status = cudaGetDeviceCount(&device_count);
    ASSERT_EQ(status, cudaSuccess) << cudaGetErrorString(status);
    ASSERT_GT(device_count, 0) << "Qwen4-Exp forward tests require a visible CUDA GPU.";
#endif
  }
};

}  // namespace ksana_llm
