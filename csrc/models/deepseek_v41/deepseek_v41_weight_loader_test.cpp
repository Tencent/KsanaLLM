/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v41/deepseek_v41_weight_utils.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "configure/environment.h"
#include "configure/model_structures.h"
#include "layers/matmul_layer.h"
#include "layers/matmul_layer_factory.h"
#include "models/base/fake_weight_for_test.h"
#include "models/deepseek_v41/deepseek_v41_weight_loader.h"
#include "test.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/singleton.h"
#include "utils/weight_layout.h"

#ifdef ENABLE_DCU
#  include "layers/hygon/test_dtype_helpers.h"
#endif

#ifdef ENABLE_CUDA
#  include "device/nvidia/nccl_utils.h"
#elif defined(ENABLE_KUNLUN)
#  include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#  include "models/base/common_model_weight_loader.h"
#  include "models/base/host_weight_utils.h"
#endif

using namespace ksana_llm;

namespace {

// compress_ratios of the released DeepSeek-V4.1 checkpoint (40 main layers + 3 DSpark stages).
// Every KV compressor layer (2/8/14/20) is either ratio 2 (has a gate) or ratio 1 (wkv only).
std::vector<uint32_t> ReferenceCompressRatios() {
  std::vector<uint32_t> ratios(43, 1);
  ratios[0] = 0;
  ratios[1] = 0;
  for (size_t i = 2; i <= 19; ++i) {
    ratios[i] = 2;
  }
  ratios[40] = 0;
  ratios[41] = 0;
  ratios[42] = 0;
  return ratios;
}

}  // namespace

// ---------------------------------------------------------------------------
// Python vision ownership and C++ routing-bias retention
// ---------------------------------------------------------------------------

TEST(V41VlmWeightFilterTest, DropsVisionAndAlignerTensors) {
  EXPECT_TRUE(IsV41VlmWeightName("vision.blocks.0.attn.wqkv.weight"));
  EXPECT_TRUE(IsV41VlmWeightName("vision.norm.weight"));
  EXPECT_TRUE(IsV41VlmWeightName("aligner.w1.weight"));
  EXPECT_TRUE(IsV41VlmWeightName("aligner.w2.bias"));
  EXPECT_TRUE(IsV41VlmWeightName("image_start"));
  EXPECT_TRUE(IsV41VlmWeightName("image_end"));
  EXPECT_TRUE(IsV41VlmWeightName("image_newline"));
}

TEST(V41VlmWeightFilterTest, KeepsRoutingBiases) {
  EXPECT_FALSE(IsV41VlmWeightName("layers.0.ffn.gate.bias_vl"));
  EXPECT_FALSE(IsV41VlmWeightName("mtp.2.ffn.gate.bias_vl"));
  EXPECT_FALSE(IsV41VlmWeightName("layers.0.ffn.gate.bias"));
}

TEST(V41VlmWeightFilterTest, KeepsTextWeights) {
  EXPECT_FALSE(IsV41VlmWeightName("model.layers.5.self_attn.wq_a.weight"));
  EXPECT_FALSE(IsV41VlmWeightName("model.embed_tokens.weight"));
  EXPECT_FALSE(IsV41VlmWeightName("lm_head.weight"));
  EXPECT_FALSE(IsV41VlmWeightName("model.layers.1.engram.embed.weight"));
}

// ---------------------------------------------------------------------------
// Engram classification
// ---------------------------------------------------------------------------

TEST(V41EngramWeightTest, DetectsEngramTensors) {
  EXPECT_TRUE(IsV41EngramWeightName("model.layers.1.engram.embed.weight"));
  EXPECT_TRUE(IsV41EngramWeightName("model.layers.1.engram.embed.weight_scale_inv"));
  EXPECT_TRUE(IsV41EngramWeightName("model.layers.14.engram.wkv.weight"));
  EXPECT_TRUE(IsV41EngramWeightName("model.layers.14.engram.q_weight"));
  EXPECT_TRUE(IsV41EngramWeightName("model.layers.14.engram.k_weight"));
}

TEST(V41EngramWeightTest, NonEngramWeightsAreNotDetected) {
  EXPECT_FALSE(IsV41EngramWeightName("model.layers.1.mlp.experts.up_gate_proj.weight"));
  EXPECT_FALSE(IsV41EngramWeightName("model.layers.1.self_attn.wq_a.weight"));
  EXPECT_FALSE(IsV41EngramWeightName("model.embed_tokens.weight"));
}

TEST(V41EngramWeightTest, OnlyTheEmbedTableStaysOnHost) {
  EXPECT_TRUE(IsV41EngramEmbedWeightName("model.layers.1.engram.embed.weight"));
  EXPECT_TRUE(IsV41EngramEmbedWeightName("model.layers.1.engram.embed.weight_scale_inv"));
  EXPECT_TRUE(IsV41EngramEmbedWeightName("layers.1.engram.embed.scale"));
  // The remaining Engram weights are replicated onto device, so they must not be dropped.
  EXPECT_FALSE(IsV41EngramEmbedWeightName("model.layers.1.engram.wkv.weight"));
  EXPECT_FALSE(IsV41EngramEmbedWeightName("model.layers.1.engram.wkv.weight_scale_inv"));
  EXPECT_FALSE(IsV41EngramEmbedWeightName("model.layers.1.engram.q_weight"));
  EXPECT_FALSE(IsV41EngramEmbedWeightName("model.layers.1.engram.k_weight"));
}

// ---------------------------------------------------------------------------
// Un-fused KV compressor (`wkv` without a companion `wgate`)
// ---------------------------------------------------------------------------

TEST(V41UnfusedCompressorTest, RatioOneLayerIsKeptStandalone) {
  const std::vector<uint32_t> ratios = ReferenceCompressRatios();
  // Layer 20 has ratio 1 and ships no wgate, so its wkv must not be fused into wkv_gate.
  EXPECT_TRUE(IsV41UnfusedCompressorWeightName("model.layers.20.self_attn.compressor.wkv.weight", ratios));
}

TEST(V41UnfusedCompressorTest, RatioGreaterThanOneLayerKeepsV4Fusion) {
  const std::vector<uint32_t> ratios = ReferenceCompressRatios();
  for (int layer : {2, 8, 14}) {
    EXPECT_FALSE(IsV41UnfusedCompressorWeightName(
        "model.layers." + std::to_string(layer) + ".self_attn.compressor.wkv.weight", ratios));
    EXPECT_FALSE(IsV41UnfusedCompressorWeightName(
        "model.layers." + std::to_string(layer) + ".self_attn.compressor.wgate.weight", ratios));
  }
}

TEST(V41UnfusedCompressorTest, IgnoresNonWkvCompressorWeights) {
  const std::vector<uint32_t> ratios = ReferenceCompressRatios();
  // carrier / norm / gate are handled by the V4 loader either way.
  EXPECT_FALSE(IsV41UnfusedCompressorWeightName("model.layers.20.self_attn.compressor.norm.weight", ratios));
  EXPECT_FALSE(IsV41UnfusedCompressorWeightName("model.layers.20.self_attn.compressor.wgate.weight", ratios));
}

TEST(V41UnfusedCompressorTest, IgnoresIndexerCompressor) {
  const std::vector<uint32_t> ratios = ReferenceCompressRatios();
  // The (V4-only) indexer compressor keeps the shared behaviour.
  EXPECT_FALSE(IsV41UnfusedCompressorWeightName("model.layers.2.attn.indexer.compressor.wkv.weight", ratios));
  EXPECT_FALSE(IsV41UnfusedCompressorWeightName("model.layers.2.self_attn.indexer.compressor.wkv.weight", ratios));
}

TEST(V41UnfusedCompressorTest, UnknownLayerOrMissingRatiosKeepsV4Fusion) {
  // No compress_ratios at all (e.g. a plain V4 checkpoint): never claim the weight.
  const std::vector<uint32_t> empty;
  EXPECT_FALSE(IsV41UnfusedCompressorWeightName("model.layers.20.self_attn.compressor.wkv.weight", empty));

  // Layer index beyond the array.
  const std::vector<uint32_t> ratios = ReferenceCompressRatios();
  EXPECT_FALSE(IsV41UnfusedCompressorWeightName("model.layers.100.self_attn.compressor.wkv.weight", ratios));

  // Unparsable layer index.
  EXPECT_FALSE(IsV41UnfusedCompressorWeightName("model.compressor.wkv.weight", ratios));
}

TEST(V41UnfusedCompressorTest, NeverClaimsMtpNamespaceWeights) {
  const std::vector<uint32_t> ratios = ReferenceCompressRatios();
  // `GetLayerIdxFromName` returns the relative stage index for `model.mtp.<K>.*`, which is not a
  // valid `compress_ratios` index. MTP stages ship no KV compressor, so nothing under `.mtp.` may be
  // claimed even when the stage index happens to point at a ratio<=1 backbone layer.
  EXPECT_FALSE(IsV41UnfusedCompressorWeightName("model.mtp.0.self_attn.compressor.wkv.weight", ratios));
  EXPECT_FALSE(IsV41UnfusedCompressorWeightName("model.mtp.1.self_attn.compressor.wkv.weight", ratios));
  EXPECT_FALSE(IsV41UnfusedCompressorWeightName("model.mtp.2.self_attn.compressor.wkv.weight", ratios));
}

// ---------------------------------------------------------------------------
// DSpark stage expert count (pure helper, no device needed)
// ---------------------------------------------------------------------------

TEST(V41DsparkRoutedExpertsTest, UsesStageExpertCountWhenDeclared) {
  DsparkConfig dspark;
  dspark.dspark_n_routed_experts = 128;
  // DeepSeek-V4.1: the DSpark stages route over 128 experts while the backbone has 384, so the
  // stage gate / expert tensors must be sized from 128 (not from the backbone count).
  EXPECT_EQ(dspark.RoutedExperts(384), 128u);
}

TEST(V41DsparkRoutedExpertsTest, FallsBackToBackboneWhenUnset) {
  // 0 still means "same as the main model": the parser normalizes an absent key, this covers
  // hand-built configs and keeps the loader's per-layer sizing safe either way.
  const DsparkConfig dspark;
  EXPECT_EQ(dspark.RoutedExperts(256), 256u);
  EXPECT_EQ(dspark.RoutedExperts(384), 384u);
}

TEST(V41DsparkExpertsPerTokTest, UsesStageTopkWhenDeclared) {
  DsparkConfig dspark;
  dspark.dspark_num_experts_per_tok = 3;
  // DeepSeek-V4.1: the DSpark stages route to 3 experts per token while the backbone selects 6,
  // so the stage's gating / workspace must be sized from 3 (not from the backbone topk).
  EXPECT_EQ(dspark.ExpertsPerTok(6), 3u);
}

TEST(V41DsparkExpertsPerTokTest, FallsBackToBackboneWhenUnset) {
  // 0 still means "same as the main model": the parser normalizes an absent key, this covers
  // hand-built configs and keeps the MoE layer factory's per-layer topk safe either way.
  const DsparkConfig dspark;
  EXPECT_EQ(dspark.ExpertsPerTok(6), 6u);
  EXPECT_EQ(dspark.ExpertsPerTok(8), 8u);
}

// ---------------------------------------------------------------------------
// Combined ownership decision
// ---------------------------------------------------------------------------

TEST(V41OwnedWeightTest, ClaimsEngramAndUnfusedCompressorOnly) {
  const std::vector<uint32_t> ratios = ReferenceCompressRatios();

  // Claimed by this loader.
  EXPECT_TRUE(IsV41OwnedWeightName("model.layers.1.engram.embed.weight", ratios));
  EXPECT_TRUE(IsV41OwnedWeightName("model.layers.1.engram.embed.weight_scale_inv", ratios));
  EXPECT_TRUE(IsV41OwnedWeightName("model.layers.14.engram.wkv.weight", ratios));
  EXPECT_TRUE(IsV41OwnedWeightName("model.layers.14.engram.q_weight", ratios));
  EXPECT_TRUE(IsV41OwnedWeightName("model.layers.14.engram.k_weight", ratios));
  EXPECT_TRUE(IsV41OwnedWeightName("model.layers.20.self_attn.compressor.wkv.weight", ratios));

  // Delegated to the V4 loader.
  EXPECT_FALSE(IsV41OwnedWeightName("model.layers.2.self_attn.compressor.wkv.weight", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.layers.2.self_attn.compressor.wgate.weight", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.layers.2.self_attn.compressor.norm.weight", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.layers.2.self_attn.indexer.wk.weight", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.layers.2.self_attn.indexer.k_norm.weight", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.layers.0.self_attn.wq_a.weight", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.layers.0.self_attn.wq_a.weight_scale_inv", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.layers.0.self_attn.attn_sink", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.layers.0.mlp.gate.e_score_correction_bias", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.layers.0.mlp.gate.e_score_correction_bias_vl", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.layers.0.mlp.experts.0.up_proj.weight", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.layers.0.hc_attn_fn", ratios));
  // Real internal spellings of the DSpark stage weights (the weight map rewrites `mtp.N.*` into
  // `model.mtp.N.*`; the shared V4 loader only later maps them onto `model.layers.<num_layer+N>.*`).
  EXPECT_FALSE(IsV41OwnedWeightName("model.mtp.0.main_proj.weight", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.mtp.2.markov_head.markov_w1.weight", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.mtp.2.confidence_head.proj.weight", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.mtp.0.self_attn.compressor.wkv.weight", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.embed_tokens.weight", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("lm_head.weight", ratios));
}

namespace ksana_llm {

TEST(V41TinyGemmWeightTest, OnlyMeasuredProjectionNamesAndShapes) {
  EXPECT_TRUE(IsV41TinyGemmWeight("model.layers.0.mlp.gate.weight", {384, 5120}));
  EXPECT_TRUE(IsV41TinyGemmWeight("model.mtp.0.mlp.gate.weight", {128, 5120}));
  EXPECT_TRUE(IsV41TinyGemmWeight("model.layers.2.self_attn.indexer.weights_proj.weight", {32, 5120}));
  EXPECT_TRUE(IsV41TinyGemmWeight("model.layers.2.self_attn.indexer.wk.weight", {128, 512}));
  EXPECT_FALSE(IsV41TinyGemmWeight("model.layers.0.mlp.gate.weight", {256, 5120}));
  EXPECT_FALSE(IsV41TinyGemmWeight("model.layers.0.mlp.gate.weight", {384, 4096}));
  EXPECT_FALSE(IsV41TinyGemmWeight("model.layers.2.self_attn.compressor.wkv.weight", {512, 5120}));
  EXPECT_FALSE(IsV41TinyGemmWeight("model.layers.2.self_attn.indexer.wq_b.weight", {128, 512}));
  EXPECT_FALSE(IsV41TinyGemmWeight("model.layers.0.mlp.gate.weight", {}));
  EXPECT_FALSE(IsV41TinyGemmWeight("model.layers.0.mlp.gate.weight", {384}));
  EXPECT_FALSE(IsV41TinyGemmWeight("model.layers.0.mlp.gate.weight", {384, 5120, 1}));
}

// ---------------------------------------------------------------------------
// Engram wkv column-parallel sharding (DeepSeekV41WeightLoader::ProcessV41OwnedWeights).
//
// The wkv projection weight [kv_width, K] (kv_width = (hc_mult + 1) * hidden_units) and its
// fp32 scales (blockwise on CUDA, per-row on Kunlun) are split along dim 0 across the full TP size
// with no transpose. Other Engram weights (q_weight / k_weight) are replicated, and the embed hash
// table never reaches device. These tests exercise the real loader through the public ProcessModelWeights.
// ---------------------------------------------------------------------------

class DeepSeekV41EngramWkvShardTest : public testing::Test {
 protected:
  // Scaled-down released-checkpoint geometry: hidden 128, hc_mult 3 -> kv_width = 4 * 128 = 512.
  // TP in {1, 2, 4} divides it into 64-aligned slices and keeps the 128-block scale rows even.
  static constexpr size_t kHidden = 128;
  static constexpr uint32_t kHcMult = 3;
  static constexpr size_t kKvWidth = (kHcMult + 1) * kHidden;
  static constexpr size_t kBlock = 128;
#ifdef ENABLE_KUNLUN
  static constexpr DataType kWkvDtype = DataType::TYPE_INT8;
  static constexpr size_t kWkvScaleRows = kKvWidth;
#else
  static constexpr DataType kWkvDtype = DataType::TYPE_FP8_E4M3;
  static constexpr size_t kWkvScaleRows = kKvWidth / kBlock;
#endif
  static constexpr size_t kWkvScaleCols = 1;

  void SetUp() override {
    original_parallel_config_ =
        Singleton<Environment>::GetInstance()->schedule_config_parser_.runtime_config_.parallel_basic_config;
    original_full_shared_expert_ =
        Singleton<Environment>::GetInstance()->schedule_config_parser_.runtime_config_.enable_full_shared_expert;
    original_lm_head_int8_ =
        Singleton<Environment>::GetInstance()->schedule_config_parser_.runtime_config_.enable_lm_head_int8;
    original_adaptive_mtp_ =
        Singleton<Environment>::GetInstance()->schedule_config_parser_.runtime_config_.enable_adaptive_mtp;
  }

  void TearDown() override {
    DeviceSynchronize();
    Singleton<Environment>::GetInstance()->schedule_config_parser_.runtime_config_.parallel_basic_config =
        original_parallel_config_;
    Singleton<Environment>::GetInstance()->schedule_config_parser_.runtime_config_.enable_full_shared_expert =
        original_full_shared_expert_;
    Singleton<Environment>::GetInstance()->schedule_config_parser_.runtime_config_.enable_lm_head_int8 =
        original_lm_head_int8_;
    Singleton<Environment>::GetInstance()->schedule_config_parser_.runtime_config_.enable_adaptive_mtp =
        original_adaptive_mtp_;
  }

  void BuildLoader(size_t tp, uint32_t hc_mult, size_t hidden, bool with_mhc = true, bool enable_lm_head_int8 = false,
                   bool enable_adaptive_mtp = false, size_t cp = 1, bool full_shared_expert = false) {
    InitLoguru();
    SetDevice(0);
    const auto& env = Singleton<Environment>::GetInstance();
    context_ = std::make_shared<Context>();
    context_->global.reset(new GlobalContext(tp, 1, 1, env, cp, cp > 1 ? 1 : 0, cp > 1 ? 1 : 0));
    context_->global->InitDistributedConfig();
    context_->device = std::make_shared<DeviceContext>(1);
#ifdef ENABLE_CUDA
    ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
    context_->device->ext->InitNcclParam(nccl_uid);
#endif

    auto v41_config = std::make_shared<DeepSeekV41Config>();
    v41_config->type = "deepseek_v41";
    v41_config->num_layer = 4;
    v41_config->num_nextn_predict_layers = 1;
    v41_config->hidden_units = hidden;
    v41_config->size_per_head = 64;
    v41_config->head_num = 1;
    v41_config->vocab_size = 100;
    v41_config->weight_data_type = DataType::TYPE_BF16;
    v41_config->quant = &v41_config->quant_config;
    v41_config->is_compressed_tensors = false;
    v41_config->tensor_para_size = tp;
    v41_config->attn_data_para_size = 1;
    v41_config->expert_para_size = 1;
    v41_config->moe_tensor_para_size = 1;

    v41_config->moe = &v41_config->moe_config;
    v41_config->moe_config.num_experts = 4;
    v41_config->moe_config.moe_inter_size = 128;
    v41_config->moe_config.shared_expert_inter_size = 128;
    v41_config->moe_config.use_vllm_moe = false;
    v41_config->moe_config.first_k_dense_replace = 0;

    // dspark_n_routed_experts stays 0, so the DSpark check in the V4.1 constructor falls back to
    // the backbone expert count and passes.
    v41_config->dspark = &v41_config->dspark_config;
    v41_config->dspark_config.dspark_block_size = 0;

    v41_config->expert_parallel_config.expert_world_size = 1;
    v41_config->expert_parallel_config.expert_para_size = 1;
    v41_config->expert_parallel_config.expert_node_rank = 0;

#ifdef ENABLE_KUNLUN
    v41_config->quant_config.method = QUANT_W4A8_KLX;
#else
    v41_config->quant_config.is_fp8_blockwise = true;
    v41_config->quant_config.expert_dtype = "fp4";
    v41_config->quant_config.weight_block_size = {kBlock, kBlock};
#endif

    v41_config->dsv4_attn = &v41_config->dsv4_attn_config;
    v41_config->dsv4_attn_config.q_lora_rank = 16;
    v41_config->dsv4_attn_config.o_groups = 8;
    v41_config->dsv4_attn_config.o_lora_rank = 16;
    v41_config->dsv4_attn_config.qk_rope_head_dim = 8;
    v41_config->dsv41_attn = &v41_config->dsv41_attn_config;

    v41_config->mhc_config.hc_mult = hc_mult;
    if (with_mhc) {
      v41_config->mhc = &v41_config->mhc_config;
    }
    model_config_ = v41_config;

    env->SetBaseModelConfig(v41_config);

    PipelineConfig pipeline_config;
    pipeline_config.lower_layer_idx = 0;
    pipeline_config.upper_layer_idx = 3;
    pipeline_config.lower_nextn_layer_idx = 4;
    pipeline_config.upper_nextn_layer_idx = 4;
    env->SetPipelineConfig(pipeline_config);

    env->schedule_config_parser_.runtime_config_.parallel_basic_config.tensor_parallel_size = tp;
    env->schedule_config_parser_.runtime_config_.parallel_basic_config.attn_data_parallel_size = 1;
    env->schedule_config_parser_.runtime_config_.parallel_basic_config.attn_tensor_parallel_size = tp;
    env->schedule_config_parser_.runtime_config_.mtp_step_num = 1;
    env->schedule_config_parser_.runtime_config_.parallel_basic_config.attn_cp_size = cp;
    env->schedule_config_parser_.runtime_config_.parallel_basic_config.deployment_mode = cp > 1 ? 1 : 0;
    env->schedule_config_parser_.runtime_config_.parallel_basic_config.decode_grouping = cp > 1 ? 1 : 0;
    env->schedule_config_parser_.runtime_config_.enable_full_shared_expert = full_shared_expert;
    env->schedule_config_parser_.runtime_config_.enable_lm_head_int8 = enable_lm_head_int8;
    env->schedule_config_parser_.runtime_config_.enable_adaptive_mtp = enable_adaptive_mtp;

    weight_loader_ = std::make_unique<DeepSeekV41WeightLoader>(model_config_, env, context_);
  }

  Status ProcessWeights(int dev_rank, const std::unordered_map<std::string, Tensor>& host_weights,
                        std::unordered_map<std::string, Tensor>& device_weights,
                        std::unordered_map<std::string, Tensor>& left_host_weights) {
    return weight_loader_->ProcessModelWeights(host_weights, dev_rank, device_weights, left_host_weights);
  }

  // Engram wkv values use FP8 on CUDA and INT8 on Kunlun, with row-index byte patterns.
  // FP32 scales are [kv_width/128, hidden/128] on CUDA and [kv_width, 1] on Kunlun.
  void AddEngramWkvHostWeights(std::unordered_map<std::string, Tensor>& host, size_t kv_width, size_t hidden) {
    host["model.layers.1.engram.wkv.weight"] = HostWkvRows(kv_width, hidden);
#ifdef ENABLE_KUNLUN
    host["model.layers.1.engram.wkv.weight_scale_inv"] = HostScaleRows(kv_width, 1);
#else
    host["model.layers.1.engram.wkv.weight_scale_inv"] = HostScaleRows(kv_width / kBlock, hidden / kBlock);
#endif
  }

  Tensor HostWkvRows(size_t rows, size_t cols) {
    Tensor t(MemoryLocation::LOCATION_HOST, kWkvDtype, {rows, cols});
    uint8_t* p = t.GetPtr<uint8_t>();
    for (size_t r = 0; r < rows; ++r) {
      std::fill_n(p + r * cols, cols, static_cast<uint8_t>(r));
    }
    return t;
  }

  Tensor HostScaleRows(size_t rows, size_t cols) {
    Tensor t(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP32, {rows, cols});
    float* p = t.GetPtr<float>();
    for (size_t r = 0; r < rows; ++r) {
      std::fill_n(p + r * cols, cols, static_cast<float>(r + 1));
    }
    return t;
  }

  Tensor HostBf16Rows(size_t rows, size_t cols) {
    Tensor t(MemoryLocation::LOCATION_HOST, DataType::TYPE_BF16, {rows, cols});
    bfloat16* p = t.GetPtr<bfloat16>();
    for (size_t r = 0; r < rows; ++r) {
#ifdef ENABLE_KUNLUN
      std::fill_n(p + r * cols, cols, kunlun_host::Fp32ToBf16Rounded(static_cast<float>(r + 1)));
#else
#  ifdef ENABLE_DCU
      std::fill_n(p + r * cols, cols, hygon_test::FromFloat<bfloat16>(static_cast<float>(r + 1)));
#  else
      std::fill_n(p + r * cols, cols, bfloat16(static_cast<float>(r + 1)));
#  endif
#endif
    }
    return t;
  }

  std::vector<uint8_t> ReadDeviceBytes(const Tensor& t) {
    std::vector<uint8_t> host(t.GetTotalBytes());
    StreamSynchronize(context_->device->GetMemoryManageStream());
    DeviceSynchronize();
    Memcpy(host.data(), t.GetPtr<void>(), t.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    return host;
  }

  // The dim-0 row window [row_begin, row_end) of a row-major host tensor, as raw bytes.
  std::vector<uint8_t> HostRowBytes(const Tensor& t, size_t row_begin, size_t row_end) {
    const size_t row_bytes = t.shape[1] * t.GetDTypeSize();
    const uint8_t* base = reinterpret_cast<const uint8_t*>(t.GetPtr<void>());
    return std::vector<uint8_t>(base + row_begin * row_bytes, base + row_end * row_bytes);
  }

  std::shared_ptr<BaseModelConfig> model_config_;
  std::shared_ptr<Context> context_;
  std::unique_ptr<DeepSeekV41WeightLoader> weight_loader_;
  bool original_lm_head_int8_ = false;
  bool original_adaptive_mtp_ = false;
  ParallelismBasicConfig original_parallel_config_;
  bool original_full_shared_expert_ = false;
};

#ifdef ENABLE_CUDA
TEST_F(DeepSeekV41EngramWkvShardTest, TinyGemmKeepsMeasuredWeightLayout) {
  BuildLoader(1, kHcMult, kHidden);
  const std::string name = "model.layers.0.mlp.gate.weight";
  Tensor host(LOCATION_HOST, TYPE_BF16, {384, 5120});
  std::fill_n(host.GetPtr<bfloat16>(), host.GetElementNumber(), static_cast<bfloat16>(0.125f));
  std::unordered_map<std::string, Tensor> weights, leftover;
  ASSERT_TRUE(ProcessWeights(0, {{name, host}}, weights, leftover).OK());
  StreamSynchronize(context_->device->GetMemoryManageStream());
  ASSERT_EQ(weights.at(name).shape, host.shape);
  EXPECT_TRUE(IsUntransposedWeight(name));
  ASSERT_TRUE(weight_loader_->PostProcessModelWeights(weights, 0).OK());
  StreamSynchronize(context_->device->GetMemoryManageStream());
  EXPECT_EQ(weights.at(name).shape, host.shape);
  auto base_weight = std::make_shared<FakeWeight>(0);
  base_weight->weights_map_[name] = weights.at(name);
  RuntimeConfig runtime;
  runtime.inter_data_type = TYPE_BF16;
  MatMulLayerFactory factory(runtime, 0, context_);
  auto enabled = std::dynamic_pointer_cast<MatMulLayer>(
      factory.AutoCreateLayer(base_weight, name, TYPE_BF16, TYPE_BF16, TYPE_BF16, DEFAULT_LINEAR_BACKEND, {}));
  ASSERT_NE(enabled, nullptr);
  EXPECT_TRUE(enabled->ConsumesUntransposedWeight());
  EXPECT_EQ(enabled->use_tiny_bf16_gemm_, context_->device->ext->GetComputeCapacity() == 90);
}

TEST_F(DeepSeekV41EngramWkvShardTest, TinyGemmRewritesDraftRouterName) {
  BuildLoader(1, kHcMult, kHidden);
  auto config = std::dynamic_pointer_cast<DeepSeekV41Config>(model_config_);
  config->moe_config.num_experts = 384;
  config->dspark_config.dspark_n_routed_experts = 128;
  const std::string raw_name = "model.mtp.0.mlp.gate.weight";
  const std::string model_name = "model.layers.4.mlp.gate.weight";
  Tensor host(LOCATION_HOST, TYPE_BF16, {128, 5120});
  std::fill_n(host.GetPtr<bfloat16>(), host.GetElementNumber(), static_cast<bfloat16>(0.125f));
  std::unordered_map<std::string, Tensor> weights, leftover;
  ASSERT_TRUE(ProcessWeights(0, {{raw_name, host}}, weights, leftover).OK());
  ASSERT_EQ(weights.count(model_name), 1u);
  EXPECT_EQ(weights.count(raw_name), 0u);
  EXPECT_TRUE(IsUntransposedWeight(model_name));
  ASSERT_TRUE(weight_loader_->PostProcessModelWeights(weights, 0).OK());
  EXPECT_EQ(weights.at(model_name).shape, host.shape);
  EXPECT_EQ(ReadDeviceBytes(weights.at(model_name)), HostRowBytes(host, 0, 128));
}
#endif

class DeepSeekV41ConfidenceHeadTest : public DeepSeekV41EngramWkvShardTest {};

TEST_F(DeepSeekV41ConfidenceHeadTest, FixedWidthFiltersConfidenceBeforeLoading) {
  BuildLoader(1, kHcMult, kHidden);
  std::vector<std::string> names = {"mtp.0.confidence_head.proj.weight", "mtp.0.main_proj.weight"};
  ASSERT_TRUE(weight_loader_->FilterWeightNames(names).OK());
  EXPECT_EQ(names, std::vector<std::string>({"mtp.0.main_proj.weight"}));
}

TEST_F(DeepSeekV41ConfidenceHeadTest, AdaptiveKeepsConfidenceWeightName) {
  BuildLoader(1, kHcMult, kHidden, true, false, true);
  std::vector<std::string> names = {"mtp.0.confidence_head.proj.weight"};
  ASSERT_TRUE(weight_loader_->FilterWeightNames(names).OK());
  EXPECT_EQ(names, std::vector<std::string>({"mtp.0.confidence_head.proj.weight"}));
}

TEST_F(DeepSeekV41ConfidenceHeadTest, FixedWidthSkipsConfidenceDuringProcessing) {
  BuildLoader(1, kHcMult, kHidden);
  std::unordered_map<std::string, Tensor> host, device, left;
  host["model.mtp.0.confidence_head.proj.weight"] = Tensor(LOCATION_HOST, TYPE_FP32, {1, 8});
  ASSERT_TRUE(ProcessWeights(0, host, device, left).OK());
  EXPECT_EQ(device.count("model.layers.4.confidence_head.proj.weight"), 0u);
  EXPECT_TRUE(weight_loader_->PostProcessModelWeights(device, 0).OK());
}

TEST_F(DeepSeekV41ConfidenceHeadTest, AdaptiveLoadsAndTransposesBf16Confidence) {
  BuildLoader(1, kHcMult, kHidden, true, false, true);
  std::unordered_map<std::string, Tensor> host, device, left;
  host["model.mtp.0.confidence_head.proj.weight"] = HostBf16Rows(1, 8);
  ASSERT_TRUE(ProcessWeights(0, host, device, left).OK());
  StreamSynchronize(context_->device->GetMemoryManageStream());
  const auto it = device.find("model.layers.4.confidence_head.proj.weight");
  ASSERT_NE(it, device.end());
  EXPECT_EQ(it->second.dtype, TYPE_BF16);
  EXPECT_EQ(it->second.shape, std::vector<size_t>({8, 1}));
  EXPECT_EQ(ReadDeviceBytes(it->second), HostRowBytes(host.at("model.mtp.0.confidence_head.proj.weight"), 0, 1));
  EXPECT_TRUE(weight_loader_->PostProcessModelWeights(device, 0).OK());
}

TEST_F(DeepSeekV41ConfidenceHeadTest, AdaptiveLoadsNonBf16ConfidenceWithoutDtypeCheck) {
  BuildLoader(1, kHcMult, kHidden, true, false, true);
  std::unordered_map<std::string, Tensor> host, device, left;
  host["model.mtp.0.confidence_head.proj.weight"] = Tensor(LOCATION_HOST, TYPE_FP32, {1, 8});
  ASSERT_TRUE(ProcessWeights(0, host, device, left).OK());
  ASSERT_EQ(device.count("model.layers.4.confidence_head.proj.weight"), 1u);
  EXPECT_EQ(device.at("model.layers.4.confidence_head.proj.weight").dtype, TYPE_FP32);
  EXPECT_TRUE(weight_loader_->PostProcessModelWeights(device, 0).OK());
}

#ifdef ENABLE_CUDA
TEST_F(DeepSeekV41EngramWkvShardTest, SharedExpertsKeepNodeWideShardsUnderAddCardCp) {
  constexpr size_t tp = 8;
  constexpr size_t inter = 1024;
  const std::string prefix = "model.layers.0.mlp.shared_expert.";
  for (size_t cp : {2u, 4u, 8u}) {
    BuildLoader(tp, kHcMult, kHidden, true, false, false, cp);
    std::unordered_map<std::string, Tensor> host;
    host[prefix + "gate_proj.weight"] = HostWkvRows(inter, kHidden);
    host[prefix + "up_proj.weight"] = HostWkvRows(inter, kHidden);
    Tensor down(LOCATION_HOST, TYPE_FP8_E4M3, {kHidden, inter});
    for (size_t i = 0; i < down.GetElementNumber(); ++i) down.GetPtr<uint8_t>()[i] = (i % inter) / (inter / tp);
    host[prefix + "down_proj.weight"] = down;
    for (int rank = 0; rank < static_cast<int>(tp); ++rank) {
      std::unordered_map<std::string, Tensor> device;
      std::unordered_map<std::string, Tensor> leftover;
      ASSERT_TRUE(ProcessWeights(rank, host, device, leftover).OK());
      const Tensor& gate_up = device.at(prefix + "gate_up_proj.weight");
      EXPECT_EQ(gate_up.shape, (std::vector<size_t>{2 * inter / tp, kHidden}));
      auto expected = HostRowBytes(host.at(prefix + "gate_proj.weight"), rank * inter / tp, (rank + 1) * inter / tp);
      const auto up = expected;
      expected.insert(expected.end(), up.begin(), up.end());
      EXPECT_EQ(ReadDeviceBytes(gate_up), expected) << "cp=" << cp << " rank=" << rank;
      const Tensor& actual_down = device.at(prefix + "down_proj.weight");
      EXPECT_EQ(actual_down.shape, (std::vector<size_t>{kHidden, inter / tp}));
      EXPECT_EQ(ReadDeviceBytes(actual_down), std::vector<uint8_t>(kHidden * inter / tp, rank))
          << "cp=" << cp << " rank=" << rank;
    }
  }
}

TEST_F(DeepSeekV41EngramWkvShardTest, FullSharedExpertsStayReplicatedWithoutAddCard) {
  constexpr size_t tp = 8;
  constexpr size_t inter = 1024;
  BuildLoader(tp, kHcMult, kHidden, true, false, false, 1, true);
  const std::string prefix = "model.layers.0.mlp.shared_expert.";
  std::unordered_map<std::string, Tensor> host;
  host[prefix + "gate_proj.weight"] = HostWkvRows(inter, kHidden);
  host[prefix + "up_proj.weight"] = HostWkvRows(inter, kHidden);
  host[prefix + "down_proj.weight"] = HostWkvRows(kHidden, inter);
  auto expected_gate_up = HostRowBytes(host.at(prefix + "gate_proj.weight"), 0, inter);
  const auto expected_up = HostRowBytes(host.at(prefix + "up_proj.weight"), 0, inter);
  expected_gate_up.insert(expected_gate_up.end(), expected_up.begin(), expected_up.end());
  for (int rank = 0; rank < static_cast<int>(tp); ++rank) {
    std::unordered_map<std::string, Tensor> device;
    std::unordered_map<std::string, Tensor> leftover;
    ASSERT_TRUE(ProcessWeights(rank, host, device, leftover).OK());
    const auto& gate_up = device.at(prefix + "gate_up_proj.weight");
    EXPECT_EQ(gate_up.shape, (std::vector<size_t>{2 * inter, kHidden}));
    EXPECT_EQ(ReadDeviceBytes(gate_up), expected_gate_up);
    const auto& down = device.at(prefix + "down_proj.weight");
    EXPECT_EQ(down.shape, (std::vector<size_t>{kHidden, inter}));
    EXPECT_EQ(ReadDeviceBytes(down), HostRowBytes(host.at(prefix + "down_proj.weight"), 0, kHidden));
  }
}
#endif

TEST_F(DeepSeekV41EngramWkvShardTest, WkvValueAndScaleAreColumnShardedPerRank) {
  BuildLoader(/*tp=*/4, kHcMult, kHidden);
  const size_t tp = 4;
  const size_t rows_per_rank = kKvWidth / tp;
  const size_t scale_rows_per_rank = kWkvScaleRows / tp;

  std::unordered_map<std::string, Tensor> host_weights;
  AddEngramWkvHostWeights(host_weights, kKvWidth, kHidden);
  const Tensor& host_value = host_weights.at("model.layers.1.engram.wkv.weight");
  const Tensor& host_scale = host_weights.at("model.layers.1.engram.wkv.weight_scale_inv");

  for (int rank = 0; rank < static_cast<int>(tp); ++rank) {
    std::unordered_map<std::string, Tensor> device_weights;
    std::unordered_map<std::string, Tensor> left_host_weights;
    Status status = ProcessWeights(rank, host_weights, device_weights, left_host_weights);
    ASSERT_TRUE(status.OK()) << "rank " << rank << ": " << status.GetMessage();

    const auto value_it = device_weights.find("model.layers.1.engram.wkv.weight");
    ASSERT_NE(value_it, device_weights.end()) << "rank " << rank;
    const Tensor& value = value_it->second;
    EXPECT_EQ(value.dtype, kWkvDtype) << "rank " << rank;
    ASSERT_EQ(value.shape, (std::vector<size_t>{rows_per_rank, kHidden})) << "rank " << rank;
    // No transpose: rank r keeps host rows [r*rows, (r+1)*rows) byte-for-byte.
    EXPECT_EQ(ReadDeviceBytes(value), HostRowBytes(host_value, rank * rows_per_rank, (rank + 1) * rows_per_rank))
        << "rank " << rank;

    const auto scale_it = device_weights.find("model.layers.1.engram.wkv.weight_scale_inv");
    ASSERT_NE(scale_it, device_weights.end()) << "rank " << rank;
    const Tensor& scale = scale_it->second;
    EXPECT_EQ(scale.dtype, DataType::TYPE_FP32) << "rank " << rank;
    ASSERT_EQ(scale.shape, (std::vector<size_t>{scale_rows_per_rank, kWkvScaleCols})) << "rank " << rank;
    EXPECT_EQ(ReadDeviceBytes(scale),
              HostRowBytes(host_scale, rank * scale_rows_per_rank, (rank + 1) * scale_rows_per_rank))
        << "rank " << rank;
  }
}

TEST_F(DeepSeekV41EngramWkvShardTest, WkvIsNotSplitAtTp1) {
  BuildLoader(/*tp=*/1, kHcMult, kHidden);

  std::unordered_map<std::string, Tensor> host_weights;
  AddEngramWkvHostWeights(host_weights, kKvWidth, kHidden);

  std::unordered_map<std::string, Tensor> device_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;
  ASSERT_TRUE(ProcessWeights(0, host_weights, device_weights, left_host_weights).OK());

  const auto& value = device_weights.at("model.layers.1.engram.wkv.weight");
  ASSERT_EQ(value.shape, (std::vector<size_t>{kKvWidth, kHidden}));
  EXPECT_EQ(ReadDeviceBytes(value), HostRowBytes(host_weights.at("model.layers.1.engram.wkv.weight"), 0, kKvWidth));
  const auto& scale = device_weights.at("model.layers.1.engram.wkv.weight_scale_inv");
  ASSERT_EQ(scale.shape, (std::vector<size_t>{kWkvScaleRows, kWkvScaleCols}));
  EXPECT_EQ(ReadDeviceBytes(scale),
            HostRowBytes(host_weights.at("model.layers.1.engram.wkv.weight_scale_inv"), 0, kWkvScaleRows));
}

TEST_F(DeepSeekV41EngramWkvShardTest, EngramQAndKWeightsAreReplicated) {
  BuildLoader(/*tp=*/4, kHcMult, kHidden);

  std::unordered_map<std::string, Tensor> host_weights;
  host_weights["model.layers.1.engram.q_weight"] = HostBf16Rows(4, kHidden);
  host_weights["model.layers.1.engram.k_weight"] = HostBf16Rows(8, kHidden);

  for (int rank : {0, 3}) {
    std::unordered_map<std::string, Tensor> device_weights;
    std::unordered_map<std::string, Tensor> left_host_weights;
    Status status = ProcessWeights(rank, host_weights, device_weights, left_host_weights);
    ASSERT_TRUE(status.OK()) << "rank " << rank << ": " << status.GetMessage();

    for (const char* name : {"model.layers.1.engram.q_weight", "model.layers.1.engram.k_weight"}) {
      const auto it = device_weights.find(name);
      ASSERT_NE(it, device_weights.end()) << "rank " << rank << " " << name;
      const Tensor& dev = it->second;
      const Tensor& host = host_weights.at(name);
      EXPECT_EQ(dev.dtype, DataType::TYPE_BF16) << "rank " << rank << " " << name;
      ASSERT_EQ(dev.shape, host.shape) << "rank " << rank << " " << name;
      EXPECT_EQ(ReadDeviceBytes(dev), HostRowBytes(host, 0, host.shape[0])) << "rank " << rank << " " << name;
    }
  }
}

TEST_F(DeepSeekV41EngramWkvShardTest, EngramEmbedTableStaysOffDevice) {
  BuildLoader(/*tp=*/2, kHcMult, kHidden);

  std::unordered_map<std::string, Tensor> host_weights;
  AddEngramWkvHostWeights(host_weights, kKvWidth, kHidden);
  // Names that normally are already dropped by FilterWeightNames; reaching ProcessModelWeights
  // exercises the host-only guard in ProcessV41OwnedWeights instead.
  host_weights["model.layers.1.engram.embed.weight"] = HostWkvRows(256, kHidden);
  host_weights["model.layers.1.engram.embed.weight_scale_inv"] = HostScaleRows(2, kHidden / kBlock);

  std::unordered_map<std::string, Tensor> device_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;
  ASSERT_TRUE(ProcessWeights(0, host_weights, device_weights, left_host_weights).OK());

  EXPECT_EQ(device_weights.find("model.layers.1.engram.embed.weight"), device_weights.end());
  EXPECT_EQ(device_weights.find("model.layers.1.engram.embed.weight_scale_inv"), device_weights.end());
  // The table is not parked in left_host_weights either: the Engram module mmaps it itself.
  EXPECT_TRUE(left_host_weights.empty());
  // The guard only covers the embed table; the companion wkv weights are still sharded.
  const auto& value = device_weights.at("model.layers.1.engram.wkv.weight");
  EXPECT_EQ(value.shape, (std::vector<size_t>{kKvWidth / 2, kHidden}));
}

TEST_F(DeepSeekV41EngramWkvShardTest, Bf16WkvValueIsRejected) {
  BuildLoader(/*tp=*/2, kHcMult, kHidden);

  std::unordered_map<std::string, Tensor> host_weights;
  host_weights["model.layers.1.engram.wkv.weight"] = HostBf16Rows(kKvWidth, kHidden);

  std::unordered_map<std::string, Tensor> device_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;
  EXPECT_THROW(ProcessWeights(0, host_weights, device_weights, left_host_weights), std::runtime_error);
}

TEST_F(DeepSeekV41EngramWkvShardTest, NonFp32WkvScaleIsRejected) {
  BuildLoader(/*tp=*/2, kHcMult, kHidden);

  std::unordered_map<std::string, Tensor> host_weights;
  host_weights["model.layers.1.engram.wkv.weight"] = HostWkvRows(kKvWidth, kHidden);
  host_weights["model.layers.1.engram.wkv.weight_scale_inv"] = HostBf16Rows(kWkvScaleRows, kWkvScaleCols);

  std::unordered_map<std::string, Tensor> device_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;
  EXPECT_THROW(ProcessWeights(0, host_weights, device_weights, left_host_weights), std::runtime_error);
}

TEST_F(DeepSeekV41EngramWkvShardTest, SliceNot64AlignedIsRejected) {
  // kv_width = (2 + 1) * 64 = 192: TP4 leaves 48 rows per rank, not 64-aligned.
  BuildLoader(/*tp=*/4, /*hc_mult=*/2, /*hidden=*/64);
  const size_t kv_width = 3 * 64;

  std::unordered_map<std::string, Tensor> host_weights;
  host_weights["model.layers.1.engram.wkv.weight"] = HostWkvRows(kv_width, 64);

  std::unordered_map<std::string, Tensor> device_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;
  EXPECT_THROW(ProcessWeights(0, host_weights, device_weights, left_host_weights), std::runtime_error);
}

TEST_F(DeepSeekV41EngramWkvShardTest, KvWidthNotDivisibleByTpIsRejected) {
  // kv_width = 512 does not divide by TP3.
  BuildLoader(/*tp=*/3, kHcMult, kHidden);

  std::unordered_map<std::string, Tensor> host_weights;
  AddEngramWkvHostWeights(host_weights, kKvWidth, kHidden);

  std::unordered_map<std::string, Tensor> device_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;
  EXPECT_THROW(ProcessWeights(0, host_weights, device_weights, left_host_weights), std::runtime_error);
}

TEST_F(DeepSeekV41EngramWkvShardTest, MissingMhcConfigIsRejected) {
  BuildLoader(/*tp=*/2, kHcMult, kHidden, /*with_mhc=*/false);

  std::unordered_map<std::string, Tensor> host_weights;
  AddEngramWkvHostWeights(host_weights, kKvWidth, kHidden);

  std::unordered_map<std::string, Tensor> device_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;
  EXPECT_THROW(ProcessWeights(0, host_weights, device_weights, left_host_weights), std::runtime_error);
}

#ifdef ENABLE_KUNLUN

class DeepSeekV41LmHeadInt8Test : public DeepSeekV41EngramWkvShardTest {
 protected:
  static constexpr size_t kVocab = 32;
  static constexpr size_t kTp = 4;

  void CheckQuantizedHead(DataType dtype) {
    BuildLoader(kTp, kHcMult, kHidden, /*with_mhc=*/true, /*enable_lm_head_int8=*/true);
    Tensor head = HostBf16Rows(kVocab, kHidden);
    if (dtype == TYPE_FP16) {
      head = Tensor(MemoryLocation::LOCATION_HOST, TYPE_FP16, {kVocab, kHidden});
      for (size_t r = 0; r < kVocab; ++r) {
        std::fill_n(head.GetPtr<float16>() + r * kHidden, kHidden,
                    kunlun_host::Fp32ToHalf<float16>(static_cast<float>(r + 1)));
      }
    }
    const std::unordered_map<std::string, Tensor> host_weights{
        {"lm_head.weight", head}, {"model.embed_tokens.weight", HostBf16Rows(kVocab, kHidden)}};
    for (size_t rank = 0; rank < kTp; ++rank) {
      SCOPED_TRACE(rank);
      if (rank != 0) {
        // Each production rank owns a loader; V4 scale conversion is intentionally one-shot.
        BuildLoader(kTp, kHcMult, kHidden, /*with_mhc=*/true, /*enable_lm_head_int8=*/true);
      }
      std::unordered_map<std::string, Tensor> device_weights, left_host_weights;
      ASSERT_TRUE(ProcessWeights(rank, host_weights, device_weights, left_host_weights).OK());
      const Tensor& weight = device_weights.at("lm_head.weight");
      ASSERT_EQ(weight.dtype, TYPE_INT8);
      ASSERT_NE(weight.weight_scales, nullptr);
      const void* weight_ptr = weight.GetPtr<void>();
      const void* scale_ptr = weight.weight_scales->GetPtr<void>();
      const auto embed_before = ReadDeviceBytes(device_weights.at("model.embed_tokens.weight"));
      ASSERT_TRUE(weight_loader_->PostProcessModelWeights(device_weights, rank).OK());
      EXPECT_EQ(weight.GetPtr<void>(), weight_ptr);
      EXPECT_EQ(weight.dtype, TYPE_INT8);
      EXPECT_EQ(weight.shape, (std::vector<size_t>{kVocab / kTp, kHidden}));
      ASSERT_NE(weight.weight_scales, nullptr);
      EXPECT_EQ(weight.weight_scales->GetPtr<void>(), scale_ptr);
      EXPECT_EQ(weight.weight_scales, &device_weights.at("lm_head.weight.int8_scale"));
      EXPECT_EQ(weight.weight_scales->dtype, TYPE_FP32);
      ASSERT_EQ(weight.weight_scales->GetElementNumber(), kVocab / kTp);
      std::vector<float> scales(kVocab / kTp);
      Memcpy(scales.data(), weight.weight_scales->GetPtr<void>(), scales.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);
      const auto codes = ReadDeviceBytes(weight);
      for (size_t row = 0; row < scales.size(); ++row) {
        // quant2d scales are absmax, not absmax/127. Each TP rank must retain its own row scales.
        EXPECT_FLOAT_EQ(scales[row], static_cast<float>(rank * scales.size() + row + 1));
        for (size_t col = 0; col < kHidden; ++col) {
          ASSERT_EQ(static_cast<int8_t>(codes[row * kHidden + col]), 127);
        }
      }
      EXPECT_EQ(device_weights.at("model.embed_tokens.weight").dtype, TYPE_BF16);
      EXPECT_EQ(ReadDeviceBytes(device_weights.at("model.embed_tokens.weight")), embed_before);
    }
  }
};

TEST_F(DeepSeekV41LmHeadInt8Test, QuantizesBf16HeadDuringLoading) { CheckQuantizedHead(TYPE_BF16); }

TEST_F(DeepSeekV41LmHeadInt8Test, QuantizesFp16HeadDuringLoading) { CheckQuantizedHead(TYPE_FP16); }

TEST_F(DeepSeekV41LmHeadInt8Test, DisabledPreservesHead) {
  BuildLoader(kTp, kHcMult, kHidden);
  const std::unordered_map<std::string, Tensor> host_weights{{"lm_head.weight", HostBf16Rows(kVocab, kHidden)}};
  std::unordered_map<std::string, Tensor> device_weights, left_host_weights;
  ASSERT_TRUE(ProcessWeights(3, host_weights, device_weights, left_host_weights).OK());
  const auto before = ReadDeviceBytes(device_weights.at("lm_head.weight"));
  ASSERT_TRUE(weight_loader_->PostProcessModelWeights(device_weights, 3).OK());
  EXPECT_EQ(device_weights.at("lm_head.weight").dtype, TYPE_BF16);
  EXPECT_EQ(ReadDeviceBytes(device_weights.at("lm_head.weight")), before);
  EXPECT_EQ(device_weights.count("lm_head.weight.int8_scale"), 0u);
}

TEST_F(DeepSeekV41LmHeadInt8Test, MissingHeadIsSkipped) {
  BuildLoader(kTp, kHcMult, kHidden, /*with_mhc=*/true, /*enable_lm_head_int8=*/true);
  std::unordered_map<std::string, Tensor> device_weights;
  EXPECT_TRUE(weight_loader_->PostProcessModelWeights(device_weights, 0).OK());
  EXPECT_TRUE(device_weights.empty());
}

TEST_F(DeepSeekV41LmHeadInt8Test, UnsupportedDtypeIsSkipped) {
  BuildLoader(kTp, kHcMult, kHidden, /*with_mhc=*/true, /*enable_lm_head_int8=*/true);
  std::unordered_map<std::string, Tensor> device_weights;
  device_weights["lm_head.weight"] = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kVocab / kTp, kHidden});
  EXPECT_TRUE(weight_loader_->PostProcessModelWeights(device_weights, 0).OK());
  EXPECT_EQ(device_weights.at("lm_head.weight").dtype, TYPE_FP32);
  EXPECT_EQ(device_weights.count("lm_head.weight.int8_scale"), 0u);
}

class KunlunWeightLoadingTest : public DeepSeekV41EngramWkvShardTest {};

TEST_F(KunlunWeightLoadingTest, PcpRejectsNonW4A8KlxBeforePostProcessing) {
  for (auto method : {QUANT_NONE, QUANT_W8A8_KLX}) {
    BuildLoader(4, kHcMult, kHidden, /*with_mhc=*/true, /*enable_lm_head_int8=*/false,
                /*enable_adaptive_mtp=*/false, /*cp=*/4);
    std::static_pointer_cast<DeepSeekV41Config>(model_config_)->quant_config.method = method;
    std::unordered_map<std::string, Tensor> weights;
    const Status status = weight_loader_->PostProcessModelWeights(weights, 0);
    EXPECT_FALSE(status.OK());
    EXPECT_NE(status.GetMessage().find("requires QUANT_W4A8_KLX"), std::string::npos);
    EXPECT_TRUE(weights.empty());
  }
}

TEST_F(KunlunWeightLoadingTest, PcpAcceptsW4A8Klx) {
  BuildLoader(4, kHcMult, kHidden, /*with_mhc=*/true, /*enable_lm_head_int8=*/false,
              /*enable_adaptive_mtp=*/false, /*cp=*/4);
  std::unordered_map<std::string, Tensor> weights;
  EXPECT_TRUE(weight_loader_->PostProcessModelWeights(weights, 0).OK());
}

TEST_F(KunlunWeightLoadingTest, NonPcpStillAcceptsNativeWeights) {
  BuildLoader(1, kHcMult, kHidden);
  std::static_pointer_cast<DeepSeekV41Config>(model_config_)->quant_config.method = QUANT_NONE;
  std::unordered_map<std::string, Tensor> weights;
  EXPECT_TRUE(weight_loader_->PostProcessModelWeights(weights, 0).OK());
}

TEST_F(KunlunWeightLoadingTest, InvalidInputLocationsReturnStatusWithoutChangingTensors) {
  BuildLoader(1, kHcMult, kHidden);
  CommonModelWeightLoader common(model_config_, Singleton<Environment>::GetInstance(), context_, true);
  Tensor host(MemoryLocation::LOCATION_HOST, TYPE_INT32, {2, 3});
  std::fill_n(host.GetPtr<int32_t>(), host.GetElementNumber(), 7);
  Tensor device;
  auto& stream = context_->device->GetMemoryManageStream();
  ASSERT_TRUE(LoadHostWeight(host, device, stream).OK());
  const auto device_before = ReadDeviceBytes(device);
  const void* host_ptr = host.GetPtr<void>();
  EXPECT_EQ(common.PermuteWeight(host, {1, 0}, 0).GetCode(), RET_INVALID_ARGUMENT);
  EXPECT_EQ(host.GetPtr<void>(), host_ptr);
  EXPECT_EQ(host.shape, (std::vector<size_t>{2, 3}));
  EXPECT_EQ(host.GetPtr<int32_t>()[0], 7);

  Tensor output = host;
  EXPECT_EQ(common.SplitOptTrans(device, output, 0, 1, false, MemoryLocation::LOCATION_HOST).GetCode(),
            RET_INVALID_ARGUMENT);
  EXPECT_EQ(output.GetPtr<void>(), host_ptr);
  EXPECT_EQ(common.TransSplitOptTrans(device, output, 0, 1, false).GetCode(), RET_INVALID_ARGUMENT);
  EXPECT_EQ(output.GetPtr<void>(), host_ptr);
  EXPECT_EQ(LoadHostWeight(device, output, stream).GetCode(), RET_INVALID_ARGUMENT);
  EXPECT_EQ(output.GetPtr<void>(), host_ptr);
  EXPECT_EQ(output.location, MemoryLocation::LOCATION_HOST);
  EXPECT_EQ(output.shape, host.shape);
  EXPECT_EQ(ReadDeviceBytes(device), device_before);
}

TEST_F(KunlunWeightLoadingTest, HostSlicesPreserveLayoutPaddingAndLifetime) {
  BuildLoader(4, kHcMult, kHidden);
  CommonModelWeightLoader common(model_config_, Singleton<Environment>::GetInstance(), context_, true);
  Tensor host(MemoryLocation::LOCATION_HOST, TYPE_INT32, {3, 5});
  for (size_t i = 0; i < 15; ++i) {
    host.GetPtr<int32_t>()[i] = i + 1;
  }
  for (size_t axis : {0u, 1u}) {
    for (int rank = 0; rank < 4; ++rank) {
      for (bool transpose : {false, true}) {
        Tensor slice = SliceHostWeight2D(host, rank, 4, axis, transpose);
        if (axis == 0) {
          Tensor common_slice;
          ASSERT_TRUE(common.SplitOptTrans(host, common_slice, rank, 4, transpose, MemoryLocation::LOCATION_HOST).OK());
          EXPECT_EQ(common_slice.location, MemoryLocation::LOCATION_HOST);
          EXPECT_EQ(common_slice.shape, slice.shape);
          EXPECT_EQ(std::memcmp(common_slice.GetPtr<void>(), slice.GetPtr<void>(), slice.GetTotalBytes()), 0);
        }
        const size_t rows = axis == 0 ? 1 : 3;
        const size_t cols = axis == 0 ? 5 : 2;
        EXPECT_EQ(slice.shape, (transpose ? std::vector<size_t>{cols, rows} : std::vector<size_t>{rows, cols}));
        for (size_t r = 0; r < rows; ++r) {
          for (size_t c = 0; c < cols; ++c) {
            const size_t src_r = axis == 0 ? rank : r;
            const size_t src_c = axis == 1 ? rank * cols + c : c;
            const int32_t expected = src_r < 3 && src_c < 5 ? host.GetPtr<int32_t>()[src_r * 5 + src_c] : 0;
            EXPECT_EQ(slice.GetPtr<int32_t>()[transpose ? c * rows + r : r * cols + c], expected);
          }
        }
      }
    }
  }
  Tensor first_row;
  ASSERT_TRUE(common.SplitOptTrans(host, first_row, 0, 3, false, MemoryLocation::LOCATION_HOST).OK());
  host = Tensor();
  EXPECT_EQ(first_row.GetPtr<int32_t>()[4], 5);
}

TEST_F(KunlunWeightLoadingTest, SplitOptTransDefaultsToDeviceWithCorrectTranspose) {
  BuildLoader(4, kHcMult, kHidden);
  CommonModelWeightLoader common(model_config_, Singleton<Environment>::GetInstance(), context_, true);
  Tensor host(MemoryLocation::LOCATION_HOST, TYPE_INT32, {8, 5});
  for (size_t i = 0; i < host.GetElementNumber(); ++i) {
    host.GetPtr<int32_t>()[i] = i + 1;
  }
  for (bool transpose : {false, true}) {
    Tensor actual;
    ASSERT_TRUE(common.SplitOptTrans(host, actual, 2, 4, transpose).OK());
    EXPECT_EQ(actual.location, MemoryLocation::LOCATION_DEVICE);
    EXPECT_EQ(actual.shape, (transpose ? std::vector<size_t>{5, 2} : std::vector<size_t>{2, 5}));
    std::vector<int32_t> data(actual.GetElementNumber());
    Memcpy(data.data(), actual.GetPtr<void>(), actual.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    for (size_t r = 0; r < 2; ++r) {
      for (size_t c = 0; c < 5; ++c) {
        EXPECT_EQ(data[transpose ? c * 2 + r : r * 5 + c], (4 + r) * 5 + c + 1);
      }
    }
  }
}

TEST_F(KunlunWeightLoadingTest, EmbeddingUsesColumnShardsWithCorrectContents) {
  BuildLoader(4, kHcMult, kHidden);
  Tensor host = HostBf16Rows(32, kHidden);
  for (size_t i = 0; i < host.GetElementNumber(); ++i) {
    host.GetPtr<uint16_t>()[i] = i;
  }
  for (int rank = 0; rank < 4; ++rank) {
    std::unordered_map<std::string, Tensor> device, left;
    ASSERT_TRUE(ProcessWeights(rank, {{"model.embed_tokens.weight", host}}, device, left).OK());
    const auto& embed = device.at("model.embed_tokens.weight");
    EXPECT_EQ(embed.shape, (std::vector<size_t>{32, kHidden / 4}));
    std::vector<uint16_t> actual(embed.GetElementNumber());
    Memcpy(actual.data(), embed.GetPtr<void>(), embed.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    for (size_t r = 0; r < 32; ++r) {
      for (size_t c = 0; c < kHidden / 4; ++c) {
        EXPECT_EQ(actual[r * (kHidden / 4) + c], host.GetPtr<uint16_t>()[r * kHidden + rank * (kHidden / 4) + c]);
      }
    }
  }
}

TEST_F(KunlunWeightLoadingTest, DevicePermuteUsesSeparateBufferAndPreservesSourceView) {
  BuildLoader(1, kHcMult, kHidden);
  Tensor host(MemoryLocation::LOCATION_HOST, TYPE_INT8, {2, 3, 4});
  for (size_t i = 0; i < host.GetElementNumber(); ++i) {
    host.GetPtr<int8_t>()[i] = i;
  }
  Tensor device;
  ASSERT_TRUE(LoadHostWeight(host, device, context_->device->GetMemoryManageStream()).OK());
  Tensor view = device.GetView(device.shape);
  const auto original = ReadDeviceBytes(view);
  const void* device_ptr = device.GetPtr<void>();
  CommonModelWeightLoader common(model_config_, Singleton<Environment>::GetInstance(), context_, true);
  ASSERT_TRUE(common.PermuteWeight(device, {0, 2, 1}, 0).OK());
  EXPECT_NE(device.GetPtr<void>(), device_ptr);
  EXPECT_EQ(view.shape, host.shape);
  EXPECT_EQ(ReadDeviceBytes(view), original);
  EXPECT_EQ(device.shape, (std::vector<size_t>{2, 4, 3}));
  const auto actual = ReadDeviceBytes(device);
  for (size_t b = 0; b < 2; ++b) {
    for (size_t r = 0; r < 3; ++r) {
      for (size_t c = 0; c < 4; ++c) {
        EXPECT_EQ(actual[(b * 4 + c) * 3 + r], host.GetPtr<uint8_t>()[(b * 3 + r) * 4 + c]);
      }
    }
  }
}

TEST_F(KunlunWeightLoadingTest, DevicePermuteAcceptsCopiesAndViewsWithoutChangingSource) {
  BuildLoader(1, kHcMult, kHidden);
  CommonModelWeightLoader common(model_config_, Singleton<Environment>::GetInstance(), context_, true);
  Tensor host(MemoryLocation::LOCATION_HOST, TYPE_INT8, {2, 3, 4});
  for (size_t i = 0; i < host.GetElementNumber(); ++i) {
    host.GetPtr<int8_t>()[i] = i;
  }
  Tensor device;
  ASSERT_TRUE(LoadHostWeight(host, device, context_->device->GetMemoryManageStream()).OK());
  const auto original = ReadDeviceBytes(device);
  Tensor alias = device;
  Tensor view = device.GetView(device.shape);
  ASSERT_TRUE(common.PermuteWeight(device, {0, 2, 1}, 0).OK());
  EXPECT_EQ(alias.shape, host.shape);
  EXPECT_EQ(ReadDeviceBytes(alias), original);
  EXPECT_EQ(ReadDeviceBytes(view), original);
  ASSERT_TRUE(common.PermuteWeight(view, {0, 2, 1}, 0).OK());
  EXPECT_EQ(ReadDeviceBytes(alias), original);
  EXPECT_EQ(view.shape, device.shape);
  EXPECT_EQ(ReadDeviceBytes(view), ReadDeviceBytes(device));
}

TEST_F(KunlunWeightLoadingTest, SharedGateUpCopiesHostSlicesIntoFinalTensor) {
  BuildLoader(4, kHcMult, kHidden);
  const std::string prefix = "model.layers.0.mlp.shared_expert.";
  const std::unordered_map<std::string, Tensor> host{{prefix + "gate_proj.weight", HostWkvRows(128, kHidden)},
                                                     {prefix + "up_proj.weight", HostWkvRows(128, kHidden)}};
  std::unordered_map<std::string, Tensor> device, left;
  ASSERT_TRUE(ProcessWeights(2, host, device, left).OK());
  const auto& fused = device.at(prefix + "gate_up_proj.weight");
  EXPECT_EQ(fused.shape, (std::vector<size_t>{64, kHidden}));
  const auto actual = ReadDeviceBytes(fused);
  for (size_t r = 0; r < 64; ++r) {
    EXPECT_EQ(actual[r * kHidden], 64 + r % 32);
  }
}

TEST_F(KunlunWeightLoadingTest, ConcatWeightSlicesPreservesRowAndColumnOrder) {
  BuildLoader(1, kHcMult, kHidden);
  CommonModelWeightLoader common(model_config_, Singleton<Environment>::GetInstance(), context_, true);
  Tensor first(MemoryLocation::LOCATION_HOST, TYPE_INT32, {2, 3});
  Tensor second(MemoryLocation::LOCATION_HOST, TYPE_INT32, {2, 3});
  for (size_t i = 0; i < 6; ++i) {
    first.GetPtr<int32_t>()[i] = i + 1;
    second.GetPtr<int32_t>()[i] = i + 7;
  }
  for (size_t axis : {0u, 1u}) {
    Tensor fused;
    ASSERT_TRUE(common.ConcatWeightSlice(second, fused, axis, 1).OK());
    ASSERT_TRUE(common.ConcatWeightSlice(first, fused, axis, 0).OK());
    EXPECT_EQ(fused.shape, (axis == 0 ? std::vector<size_t>{4, 3} : std::vector<size_t>{2, 6}));
    std::vector<int32_t> data(12);
    Memcpy(data.data(), fused.GetPtr<void>(), fused.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    for (size_t i = 0; i < data.size(); ++i) {
      const int32_t expected = axis == 0 ? i + 1 : (i / 6) * 3 + i % 3 + (i % 6 < 3 ? 1 : 7);
      EXPECT_EQ(data[i], expected);
    }
  }
}

TEST_F(KunlunWeightLoadingTest, HostCastingOnlyChangesRequiredFp32Weights) {
  BuildLoader(1, kHcMult, kHidden);
  auto config = std::static_pointer_cast<DeepSeekV4Config>(model_config_);
  const std::string bias = "model.layers.0.mlp.gate.e_score_correction_bias";
  const std::string scale = "model.layers.0.attn.wq_a.weight_scale_inv";
  const std::string other_scale = "model.layers.0.attn.other_scale";
  const std::string gate_bias = "model.layers.0.mlp.gate.bias";
  for (const auto method : {QUANT_W4A8_KLX, QUANT_NONE}) {
    config->quant_config.method = method;
    std::unordered_map<std::string, Tensor> weights;
    for (const auto& name : {bias, scale, other_scale, gate_bias}) {
      weights[name] = HostBf16Rows(2, 1);
    }
    ASSERT_TRUE(weight_loader_->PreProcessModelWeights(weights).OK());
    for (const auto& name : {bias, scale, other_scale, gate_bias}) {
      const auto& weight = weights.at(name);
      const bool use_fp32 = name == bias || (name == scale && method == QUANT_W4A8_KLX);
      EXPECT_EQ(weight.dtype, use_fp32 ? TYPE_FP32 : TYPE_BF16);
      EXPECT_EQ(weight.location, MemoryLocation::LOCATION_HOST);
      if (use_fp32) {
        EXPECT_EQ(weight.GetPtr<float>()[0], 1.f);
        EXPECT_EQ(weight.GetPtr<float>()[1], 2.f);
      }
    }
  }
}

#endif  // ENABLE_KUNLUN

#ifdef ENABLE_CUDA
namespace {

// A blockwise-FP8 device tensor filled with a byte ramp, plus its fp32 [n/block, k/block] scales
// filled with a float ramp, so every published shard can be traced back to its source element.
void AddFp8BlockTensor(std::unordered_map<std::string, Tensor>& weights, const std::string& name,
                       const std::vector<size_t>& shape, const std::vector<size_t>& scale_shape, uint8_t seed) {
  Tensor weight(LOCATION_DEVICE, TYPE_FP8_E4M3, shape);
  std::vector<uint8_t> values(weight.GetElementNumber());
  for (size_t i = 0; i < values.size(); ++i) values[i] = static_cast<uint8_t>((i + seed) % 251);
  Memcpy(weight.GetPtr<void>(), values.data(), values.size(), MEMCPY_HOST_TO_DEVICE);
  Tensor scale(LOCATION_DEVICE, TYPE_FP32, scale_shape);
  std::vector<float> scales(scale.GetElementNumber());
  for (size_t i = 0; i < scales.size(); ++i) scales[i] = static_cast<float>(i + 1);
  Memcpy(scale.GetPtr<void>(), scales.data(), scales.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE);
  auto [it, inserted] = weights.insert_or_assign(name + "_scale_inv", scale);
  weight.weight_scales = &it->second;
  weights.insert_or_assign(name, weight);
}

// Reads a strided view row by row: the shard shares the checkpoint storage, so its rows are still
// `outer_stride` elements apart while only `shape.back()` of them belong to this rank.
template <typename T>
std::vector<T> ReadStridedRows(Context& context, const Tensor& tensor) {
  KLLM_CHECK_WITH_INFO(tensor.outer_stride > 0 && tensor.shape.size() == 2, "expected a strided 2-D view");
  StreamSynchronize(context.device->GetMemoryManageStream());
  const size_t cols = tensor.shape[1];
  std::vector<T> host(tensor.GetElementNumber());
  for (size_t row = 0; row < tensor.shape[0]; ++row) {
    const void* src = tensor.GetPtr<uint8_t>() + row * tensor.outer_stride * sizeof(T);
    Memcpy(host.data() + row * cols, src, cols * sizeof(T), MEMCPY_DEVICE_TO_HOST);
  }
  return host;
}

}  // namespace

// Decode TP publishes views of the post-processed PCP attention weights: wq_b, wo_a, wo_b and attn_sink
// all stay zero-copy shards of the full weights, wo_b included - its K columns interleave inside every
// checkpoint row, so the shard keeps that row pitch in `outer_stride` instead of materializing a copy.
// Cover both the blockwise-FP8 [n, k] layout of the production checkpoint and the scale handling that
// goes with it.
TEST(V41DecodeTpWeightsTest, Fp8BlockViewsKeepTheCheckpointPitchesInPlace) {
  auto context = std::make_shared<Context>();
  context->global = std::make_shared<GlobalContext>(4, 1, 1, nullptr, 4);
  context->device = std::make_shared<DeviceContext>(1);
  const std::string prefix = "model.layers.0.self_attn";
  constexpr size_t kBlock = 32;

  std::unordered_map<std::string, Tensor> original;
  AddFp8BlockTensor(original, prefix + ".wq_b.weight", {128, 64}, {128 / kBlock, 64 / kBlock}, 0);
  AddFp8BlockTensor(original, prefix + ".wo_b.weight", {128, 256}, {128 / kBlock, 256 / kBlock}, 7);
  // The V4 post-process hands wo_a over already grouped: [groups, n, k] with [groups, n/block, k/block].
  AddFp8BlockTensor(original, prefix + ".wo_a.weight", {4, 32, 64}, {4, 32 / kBlock, 64 / kBlock}, 13);
  {
    Tensor sink(LOCATION_DEVICE, TYPE_FP32, {64});
    std::vector<float> values(64);
    for (size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>(i + 1);
    Memcpy(sink.GetPtr<void>(), values.data(), values.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE);
    original.insert_or_assign(prefix + ".attn_sink", sink);
  }

  for (int rank = 0; rank < 4; ++rank) {
    auto weights = original;
    ASSERT_TRUE(CreateDsv41DecodeTpWeights(weights, rank, 4, *context).OK());

    // wq_b: this peer's block of the decode heads, aliasing the full weight and its scales.
    const Tensor& q = weights.at(prefix + ".wq_b.decode_tp.weight");
    EXPECT_EQ(q.shape, (std::vector<size_t>{32, 64}));
    EXPECT_EQ(q.outer_stride, 0u);
    EXPECT_EQ(q.GetPtr<uint8_t>(), original.at(prefix + ".wq_b.weight").GetPtr<uint8_t>() + rank * 32 * 64);
    ASSERT_NE(q.weight_scales, nullptr);
    EXPECT_EQ(q.weight_scales, &weights.at(prefix + ".wq_b.decode_tp.weight_scale_inv"));
    EXPECT_EQ(q.weight_scales->shape, (std::vector<size_t>{1, 2}));
    EXPECT_EQ(q.weight_scales->GetPtr<float>(),
              original.at(prefix + ".wq_b.weight_scale_inv").GetPtr<float>() + rank * 2);

    // wo_a: this peer's block of the output groups.
    const Tensor& a = weights.at(prefix + ".wo_a.decode_tp.weight");
    EXPECT_EQ(a.shape, (std::vector<size_t>{1, 32, 64}));
    EXPECT_EQ(a.GetPtr<uint8_t>(), original.at(prefix + ".wo_a.weight").GetPtr<uint8_t>() + rank * 32 * 64);
    ASSERT_NE(a.weight_scales, nullptr);
    EXPECT_EQ(a.weight_scales->shape, (std::vector<size_t>{1, 1, 2}));
    EXPECT_EQ(a.weight_scales->GetPtr<float>(),
              original.at(prefix + ".wo_a.weight_scale_inv").GetPtr<float>() + rank * 2);

    // wo_b: the input channels split inside every row, so the shard aliases the checkpoint rows and
    // only narrows them; `outer_stride` carries the full row width to the GEMM.
    const Tensor& b = weights.at(prefix + ".wo_b.decode_tp.weight");
    EXPECT_EQ(b.shape, (std::vector<size_t>{128, 64}));
    EXPECT_EQ(b.outer_stride, 256u);
    EXPECT_EQ(b.GetPtr<uint8_t>(), original.at(prefix + ".wo_b.weight").GetPtr<uint8_t>() + rank * 64);
    ASSERT_NE(b.weight_scales, nullptr);
    EXPECT_EQ(b.weight_scales, &weights.at(prefix + ".wo_b.decode_tp.weight_scale_inv"));
    EXPECT_EQ(b.weight_scales->shape, (std::vector<size_t>{4, 2}));
    EXPECT_EQ(b.weight_scales->outer_stride, 8u);
    EXPECT_EQ(b.weight_scales->GetPtr<float>(),
              original.at(prefix + ".wo_b.weight_scale_inv").GetPtr<float>() + rank * 2);
    // Copies keep the pitch, so a Linear's private weight copy still reads the same shard.
    const Tensor b_copy = b;
    EXPECT_EQ(b_copy.outer_stride, 256u);
    EXPECT_EQ(b_copy.GetPtr<uint8_t>(), b.GetPtr<uint8_t>());

    const std::vector<uint8_t> strided = ReadStridedRows<uint8_t>(*context, b);
    ASSERT_EQ(strided.size(), b.GetElementNumber());
    for (size_t n = 0; n < 128; ++n) {
      for (size_t k = 0; k < 64; ++k) {
        EXPECT_EQ(strided[n * 64 + k], static_cast<uint8_t>((n * 256 + rank * 64 + k + 7) % 251))
            << "rank " << rank << " row " << n << " column " << k;
      }
    }
    const std::vector<float> strided_scales = ReadStridedRows<float>(*context, *b.weight_scales);
    ASSERT_EQ(strided_scales.size(), 8u);
    for (size_t n = 0; n < 4; ++n) {
      for (size_t k = 0; k < 2; ++k) {
        EXPECT_EQ(strided_scales[n * 2 + k], static_cast<float>(n * 8 + rank * 2 + k + 1));
      }
    }

    // attn_sink: this peer's heads out of the rotated local block (attn_tp == 1 here).
    const Tensor& sink = weights.at(prefix + ".attn_sink.decode_tp");
    EXPECT_EQ(sink.shape, (std::vector<size_t>{16}));
    EXPECT_EQ(sink.outer_stride, 0u);
    EXPECT_EQ(sink.GetPtr<float>(), original.at(prefix + ".attn_sink").GetPtr<float>() + rank * 16);
  }
}

TEST(V41DecodeTpWeightsTest, SinkViewsStayInsideTheRotatedAttentionTpShard) {
  auto context = std::make_shared<Context>();
  // tp8/cp4 => attn_tp 2, so this rank's local sink block is half of the rotated vector.
  context->global = std::make_shared<GlobalContext>(8, 1, 1, nullptr, 4);
  context->device = std::make_shared<DeviceContext>(1);
  const std::string name = "model.layers.0.self_attn.attn_sink";
  std::unordered_map<std::string, Tensor> weights;
  weights.insert_or_assign(name, Tensor(LOCATION_DEVICE, TYPE_FP32, {64}));
  const Tensor full = weights.at(name);
  ASSERT_TRUE(CreateDsv41DecodeTpWeights(weights, 1, 4, *context).OK());
  const Tensor& sink = weights.at(name + ".decode_tp");
  EXPECT_EQ(sink.shape, (std::vector<size_t>{8}));
  EXPECT_EQ(sink.GetPtr<float>(), full.GetPtr<float>() + 8);
}

TEST(V41DecodeTpWeightsTest, RejectsLayoutsItCannotSplit) {
  auto context = std::make_shared<Context>();
  context->global = std::make_shared<GlobalContext>(4, 1, 1, nullptr, 4);
  context->device = std::make_shared<DeviceContext>(1);
  const std::string name = "model.layers.0.self_attn.wq_b.weight";
  {  // a dtype whose GEMM layout decode TP does not know
    std::unordered_map<std::string, Tensor> weights;
    weights.insert_or_assign(name, Tensor(LOCATION_DEVICE, TYPE_INT8, {128, 64}));
    EXPECT_THROW(CreateDsv41DecodeTpWeights(weights, 0, 4, *context), std::runtime_error);
  }
  {  // a split that would cut a quantization block in half
    std::unordered_map<std::string, Tensor> weights;
    AddFp8BlockTensor(weights, name, {64, 64}, {2, 2}, 0);
    EXPECT_THROW(CreateDsv41DecodeTpWeights(weights, 0, 4, *context), std::runtime_error);
  }
  {  // scales that are not the fp32 blockwise layout
    std::unordered_map<std::string, Tensor> weights;
    weights.insert_or_assign(name, Tensor(LOCATION_DEVICE, TYPE_FP8_E4M3, {128, 64}));
    weights.insert_or_assign(name + "_scale_inv", Tensor(LOCATION_DEVICE, TYPE_BF16, {128, 1}));
    weights.at(name).weight_scales = &weights.at(name + "_scale_inv");
    EXPECT_THROW(CreateDsv41DecodeTpWeights(weights, 0, 4, *context), std::runtime_error);
  }
  {  // a decode rank outside the CP group
    std::unordered_map<std::string, Tensor> weights;
    EXPECT_THROW(CreateDsv41DecodeTpWeights(weights, 4, 4, *context), std::runtime_error);
  }
}
#endif  // ENABLE_CUDA

}  // namespace ksana_llm

#ifdef ENABLE_KUNLUN
TEST(V41DecodeTpWeightsTest, FourWayViewsAndColumnCopiesPreserveWeightsAndScales) {
  auto context = std::make_shared<Context>();
  context->global = std::make_shared<GlobalContext>(1, 1, 1, nullptr);
  context->device = std::make_shared<DeviceContext>(1);
  const std::string prefix = "model.layers.0.self_attn";
  std::unordered_map<std::string, Tensor> original;
  const std::vector<std::pair<std::string, std::vector<size_t>>> shapes{
      {".wq_b.weight", {64, 8}}, {".wo_a.weight", {8, 4, 8}}, {".wo_b.weight", {6, 32}}};
  for (const auto& [suffix, shape] : shapes) {
    const auto name = prefix + suffix;
    original[name] = Tensor(LOCATION_DEVICE, TYPE_INT8, shape);
    std::vector<int8_t> values(original[name].GetElementNumber());
    for (size_t i = 0; i < values.size(); ++i) values[i] = i % 97 - 48;
    Memcpy(original[name].GetPtr<void>(), values.data(), values.size(), MEMCPY_HOST_TO_DEVICE);
    const std::vector<size_t> scale_shape =
        shape.size() == 3 ? std::vector<size_t>{8, 4, 1} : std::vector<size_t>{shape[0], 1};
    original[name + "_scale_inv"] = Tensor(LOCATION_DEVICE, TYPE_FP32, scale_shape);
    std::vector<float> scales(original[name + "_scale_inv"].GetElementNumber());
    for (size_t i = 0; i < scales.size(); ++i) scales[i] = i + 1.f;
    Memcpy(original[name + "_scale_inv"].GetPtr<void>(), scales.data(), scales.size() * sizeof(float),
           MEMCPY_HOST_TO_DEVICE);
    original[name].weight_scales = &original.at(name + "_scale_inv");
    WeightStatus status;
    status.quant_mode = QuantMode::QUANT_W4A8_KLX;
    context->device->SetWeightStatus(name, status);
  }
  original[prefix + ".attn_sink"] = Tensor(LOCATION_DEVICE, TYPE_FP32, {64});
  for (int rank = 0; rank < 4; ++rank) {
    auto weights = original;
    ASSERT_TRUE(CreateDsv41DecodeTpWeights(weights, rank, 4, *context).OK());
    const auto& q = weights.at(prefix + ".wq_b.decode_tp.weight");
    EXPECT_EQ(q.shape, (std::vector<size_t>{16, 8}));
    EXPECT_EQ(q.GetPtr<int8_t>(), original.at(prefix + ".wq_b.weight").GetPtr<int8_t>() + rank * 16 * 8);
    EXPECT_EQ(q.weight_scales->GetPtr<float>(),
              original.at(prefix + ".wq_b.weight").weight_scales->GetPtr<float>() + rank * 16);
    const auto& a = weights.at(prefix + ".wo_a.decode_tp.weight");
    EXPECT_EQ(a.shape, (std::vector<size_t>{2, 4, 8}));
    EXPECT_EQ(a.GetPtr<int8_t>(), original.at(prefix + ".wo_a.weight").GetPtr<int8_t>() + rank * 2 * 4 * 8);
    EXPECT_EQ(a.weight_scales->GetPtr<float>(),
              original.at(prefix + ".wo_a.weight").weight_scales->GetPtr<float>() + rank * 2 * 4);
    const auto& b = weights.at(prefix + ".wo_b.decode_tp.weight");
    EXPECT_EQ(b.shape, (std::vector<size_t>{6, 8}));
    EXPECT_NE(b.GetPtr<int8_t>(), original.at(prefix + ".wo_b.weight").GetPtr<int8_t>());
    EXPECT_EQ(b.weight_scales->GetPtr<float>(), original.at(prefix + ".wo_b.weight").weight_scales->GetPtr<float>());
    std::vector<int8_t> copied(b.GetElementNumber());
    Memcpy(copied.data(), b.GetPtr<void>(), copied.size(), MEMCPY_DEVICE_TO_HOST);
    for (size_t row = 0; row < 6; ++row)
      for (size_t k = 0; k < 8; ++k) EXPECT_EQ(copied[row * 8 + k], int8_t((row * 32 + rank * 8 + k) % 97 - 48));
    EXPECT_EQ(weights.at(prefix + ".attn_sink.decode_tp").GetPtr<float>(),
              original.at(prefix + ".attn_sink").GetPtr<float>() + rank * 16);
    EXPECT_EQ(context->device->GetWeightStatus(prefix + ".wo_b.decode_tp.weight").layout.at("k"), 8u);
  }
}
TEST(V41DecodeTpWeightsTest, SinkViewsStayInsideTheRotatedAttentionTpShard) {
  auto context = std::make_shared<Context>();
  context->global = std::make_shared<GlobalContext>(4, 1, 1, nullptr, 2);
  context->device = std::make_shared<DeviceContext>(1);
  const std::string name = "model.layers.0.self_attn.attn_sink";
  std::unordered_map<std::string, Tensor> weights;
  weights[name] = Tensor(LOCATION_DEVICE, TYPE_FP32, {64});
  const auto full = weights.at(name);
  ASSERT_TRUE(CreateDsv41DecodeTpWeights(weights, 1, 2, *context).OK());
  const auto& sink = weights.at(name + ".decode_tp");
  EXPECT_EQ(sink.shape, (std::vector<size_t>{16}));
  EXPECT_EQ(sink.GetPtr<float>(), full.GetPtr<float>() + 16);
}
#endif
