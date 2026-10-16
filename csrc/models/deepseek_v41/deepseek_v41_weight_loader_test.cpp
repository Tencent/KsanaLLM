/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v41/deepseek_v41_weight_utils.h"

#include <string>
#include <vector>

#include "configure/model_structures.h"
#include "models/deepseek_v41/deepseek_v41_weight_loader.h"
#include "test.h"

#ifdef ENABLE_CUDA
#  include <cstdint>
#  include <memory>
#  include <unordered_map>

#  include "configure/environment.h"
#  include "device/nvidia/nccl_utils.h"
#  include "utils/logger.h"
#  include "utils/memory_utils.h"
#  include "utils/singleton.h"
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
// KUNLUN model: claim_all keeps every compressor wkv/wgate standalone
// (DeepSeekV41WeightLoader::IsV41OwnedWeight passes IsKunlunModel(), not the
// transpose-only fc_use_transb_layout_ and not a build macro)
// ---------------------------------------------------------------------------

TEST(V41UnfusedCompressorTest, ClaimAllKeepsEveryWkvAndWgateStandalone) {
  const std::vector<uint32_t> ratios = ReferenceCompressRatios();
  // KUNLUN: every compressor layer keeps wkv/wgate as standalone replicated tensors,
  // ratio>1 layers included.
  for (int layer : {2, 8, 14, 20}) {
    EXPECT_TRUE(IsV41UnfusedCompressorWeightName(
        "model.layers." + std::to_string(layer) + ".self_attn.compressor.wkv.weight", ratios,
        /*claim_all=*/true));
  }
  for (int layer : {2, 8, 14}) {
    EXPECT_TRUE(IsV41UnfusedCompressorWeightName(
        "model.layers." + std::to_string(layer) + ".self_attn.compressor.wgate.weight", ratios,
        /*claim_all=*/true));
  }
}

TEST(V41UnfusedCompressorTest, ClaimAllStillExcludesIndexerCompressorMtpNormAndApe) {
  const std::vector<uint32_t> ratios = ReferenceCompressRatios();
  // The exclusions of the default mode carry over: the V4-only indexer compressor, the MTP
  // namespace, and the non-projection compressor tensors stay on the shared V4 path.
  EXPECT_FALSE(IsV41UnfusedCompressorWeightName("model.layers.2.attn.indexer.compressor.wkv.weight", ratios, true));
  EXPECT_FALSE(
      IsV41UnfusedCompressorWeightName("model.layers.2.self_attn.indexer.compressor.wgate.weight", ratios, true));
  EXPECT_FALSE(IsV41UnfusedCompressorWeightName("model.mtp.0.self_attn.compressor.wkv.weight", ratios, true));
  EXPECT_FALSE(IsV41UnfusedCompressorWeightName("model.layers.2.self_attn.compressor.norm.weight", ratios, true));
  EXPECT_FALSE(IsV41UnfusedCompressorWeightName("model.layers.2.self_attn.compressor.ape", ratios, true));
}

TEST(V41UnfusedCompressorTest, ClaimAllToleratesMissingRatios) {
  // claim_all must not consult compress_ratios at all, so a hand-built config (no ratio vector)
  // still keeps the compressor pair standalone under the KUNLUN layout.
  const std::vector<uint32_t> empty;
  EXPECT_TRUE(IsV41UnfusedCompressorWeightName("model.layers.2.self_attn.compressor.wkv.weight", empty, true));
  EXPECT_TRUE(IsV41UnfusedCompressorWeightName("model.layers.2.self_attn.compressor.wgate.weight", empty, true));
  // ... while the default mode keeps its conservative behaviour on the same input.
  EXPECT_FALSE(IsV41UnfusedCompressorWeightName("model.layers.2.self_attn.compressor.wkv.weight", empty));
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

#ifdef ENABLE_CUDA

namespace ksana_llm {

// ---------------------------------------------------------------------------
// Engram wkv column-parallel sharding (DeepSeekV41WeightLoader::ProcessV41OwnedWeights).
//
// The wkv projection weight [kv_width, K] (kv_width = (hc_mult + 1) * hidden_units) and its
// blockwise fp32 scales are split along dim 0 across the full TP size with no transpose; every
// other Engram weight (q_weight / k_weight) is replicated, and the embed hash table never
// reaches device. These tests exercise the real loader through the public ProcessModelWeights.
// ---------------------------------------------------------------------------

class DeepSeekV41EngramWkvShardTest : public testing::Test {
 protected:
  // Scaled-down released-checkpoint geometry: hidden 128, hc_mult 3 -> kv_width = 4 * 128 = 512.
  // TP in {1, 2, 4} divides it into 64-aligned slices and keeps the 128-block scale rows even.
  static constexpr size_t kHidden = 128;
  static constexpr uint32_t kHcMult = 3;
  static constexpr size_t kKvWidth = (kHcMult + 1) * kHidden;
  static constexpr size_t kBlock = 128;

  void TearDown() override { DeviceSynchronize(); }

  void BuildLoader(size_t tp, uint32_t hc_mult, size_t hidden, bool with_mhc = true) {
    InitLoguru();
    const auto& env = Singleton<Environment>::GetInstance();
    context_ = std::make_shared<Context>();
    context_->global.reset(new GlobalContext(tp, 1, 1, env));
    context_->global->InitDistributedConfig();
    context_->device = std::make_shared<DeviceContext>(1);
    ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
    context_->device->ext->InitNcclParam(nccl_uid);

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

    v41_config->quant_config.is_fp8_blockwise = true;
    v41_config->quant_config.expert_dtype = "fp4";
    v41_config->quant_config.weight_block_size = {kBlock, kBlock};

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
    env->schedule_config_parser_.runtime_config_.enable_full_shared_expert = false;

    weight_loader_ = std::make_unique<DeepSeekV41WeightLoader>(model_config_, env, context_);
  }

  Status ProcessWeights(int dev_rank, const std::unordered_map<std::string, Tensor>& host_weights,
                        std::unordered_map<std::string, Tensor>& device_weights,
                        std::unordered_map<std::string, Tensor>& left_host_weights) {
    return weight_loader_->ProcessModelWeights(host_weights, dev_rank, device_weights, left_host_weights);
  }

  // Engram wkv host tensors for the given geometry: value [kv_width, hidden] fp8 with every row
  // filled by its row index, and the blockwise scales [kv_width/128, hidden/128] fp32 with scale
  // block j = float(j + 1).
  void AddEngramWkvHostWeights(std::unordered_map<std::string, Tensor>& host, size_t kv_width, size_t hidden) {
    host["model.layers.1.engram.wkv.weight"] = HostFp8Rows(kv_width, hidden);
    host["model.layers.1.engram.wkv.weight_scale_inv"] = HostScaleRows(kv_width / kBlock, hidden / kBlock);
  }

  Tensor HostFp8Rows(size_t rows, size_t cols) {
    Tensor t(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP8_E4M3, {rows, cols});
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
      std::fill_n(p + r * cols, cols, bfloat16(static_cast<float>(r + 1)));
    }
    return t;
  }

  std::vector<uint8_t> ReadDeviceBytes(const Tensor& t) {
    std::vector<uint8_t> host(t.GetTotalBytes());
    Memcpy(host.data(), t.GetPtr<void>(), t.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    DeviceSynchronize();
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
};

TEST_F(DeepSeekV41EngramWkvShardTest, WkvValueAndScaleAreColumnShardedPerRank) {
  BuildLoader(/*tp=*/4, kHcMult, kHidden);
  const size_t tp = 4;
  const size_t rows_per_rank = kKvWidth / tp;
  const size_t scale_rows_per_rank = (kKvWidth / kBlock) / tp;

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
    EXPECT_EQ(value.dtype, DataType::TYPE_FP8_E4M3) << "rank " << rank;
    ASSERT_EQ(value.shape, (std::vector<size_t>{rows_per_rank, kHidden})) << "rank " << rank;
    // No transpose: rank r keeps host rows [r*rows, (r+1)*rows) byte-for-byte.
    EXPECT_EQ(ReadDeviceBytes(value), HostRowBytes(host_value, rank * rows_per_rank, (rank + 1) * rows_per_rank))
        << "rank " << rank;

    const auto scale_it = device_weights.find("model.layers.1.engram.wkv.weight_scale_inv");
    ASSERT_NE(scale_it, device_weights.end()) << "rank " << rank;
    const Tensor& scale = scale_it->second;
    EXPECT_EQ(scale.dtype, DataType::TYPE_FP32) << "rank " << rank;
    ASSERT_EQ(scale.shape, (std::vector<size_t>{scale_rows_per_rank, kHidden / kBlock})) << "rank " << rank;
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
  ASSERT_EQ(scale.shape, (std::vector<size_t>{kKvWidth / kBlock, kHidden / kBlock}));
  EXPECT_EQ(ReadDeviceBytes(scale),
            HostRowBytes(host_weights.at("model.layers.1.engram.wkv.weight_scale_inv"), 0, kKvWidth / kBlock));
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
  host_weights["model.layers.1.engram.embed.weight"] = HostFp8Rows(256, kHidden);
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

TEST_F(DeepSeekV41EngramWkvShardTest, NonFp8WkvValueIsRejected) {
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
  host_weights["model.layers.1.engram.wkv.weight"] = HostFp8Rows(kKvWidth, kHidden);
  host_weights["model.layers.1.engram.wkv.weight_scale_inv"] = HostBf16Rows(kKvWidth / kBlock, kHidden / kBlock);

  std::unordered_map<std::string, Tensor> device_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;
  EXPECT_THROW(ProcessWeights(0, host_weights, device_weights, left_host_weights), std::runtime_error);
}

TEST_F(DeepSeekV41EngramWkvShardTest, SliceNot64AlignedIsRejected) {
  // kv_width = (2 + 1) * 64 = 192: TP4 leaves 48 rows per rank, not 64-aligned.
  BuildLoader(/*tp=*/4, /*hc_mult=*/2, /*hidden=*/64);
  const size_t kv_width = 3 * 64;

  std::unordered_map<std::string, Tensor> host_weights;
  host_weights["model.layers.1.engram.wkv.weight"] = HostFp8Rows(kv_width, 64);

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

}  // namespace ksana_llm

#endif  // ENABLE_CUDA

TEST(V41OwnedWeightTest, ClaimAllCompressorUnderKunlunTransbLayout) {
  const std::vector<uint32_t> ratios = ReferenceCompressRatios();
  // KUNLUN trans_b layout (claim_all): the full compressor pair is owned by the V4.1 loader.
  EXPECT_TRUE(IsV41OwnedWeightName("model.layers.2.self_attn.compressor.wkv.weight", ratios, true));
  EXPECT_TRUE(IsV41OwnedWeightName("model.layers.2.self_attn.compressor.wgate.weight", ratios, true));
  EXPECT_TRUE(IsV41OwnedWeightName("model.layers.8.self_attn.compressor.wkv.weight", ratios, true));
  // Default (CUDA): the ratio>1 pair stays delegated to the shared V4 wkv_gate fusion.
  EXPECT_FALSE(IsV41OwnedWeightName("model.layers.2.self_attn.compressor.wkv.weight", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.layers.2.self_attn.compressor.wgate.weight", ratios));
}
