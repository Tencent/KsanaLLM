/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

// Qwen4-Exp weight loader 命名分派单测：T09「Vision 权重加载兼容」+ 四类独有权重分派。
//
// 纯 CPU：不需要 CUDA / device / 真实 checkpoint，与 qwen3_5_weight_loader_test.cpp 的
// CPU 段（Qwen35LoaderCpuBase / Qwen35FilterWeightNamesTest）同构。被测的是生产的
// `Qwen4ExpWeightLoader::FilterWeightNames` 与五个 private static 谓词**本体**（非复刻）：
// `cpp_test()` 带 `-fno-access-control`（cmake/base.cmake:12），私有静态成员可直接调用。
//
// 断言里的权重名全部取自真实 checkpoint
// `/data1/models/Qwen3.8-Flash-Next-FP8/model.safetensors.index.json`
// （152089 key，其中 333 个 vision key，去重后 21 种命名模式），不是手编样例。
//
// 覆盖边界（有意留白）：
//   - `ProcessModelWeights` / `PostProcessModelWeights` 侧（TP 切分、PLE shard 合并、
//     FP8 scale 绑定、q/k norm 回写）需要 device，属 GPU fixture，本文件不搭台。
//   - `ParsePleShardName` 已由 `qwen4_exp_config_parser_test.cpp`（T12）覆盖，不重复。
//   - `ProcessCommonWeights` 的算子级分派属 GPU 路径；这里只锁**命名分派**这一层契约。

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "configure/context.h"
#include "configure/environment.h"
#include "configure/global_context.h"
#include "models/qwen4_exp/qwen4_exp_config.h"
#include "models/qwen4_exp/qwen4_exp_weight_loader.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace {

// 真实 checkpoint 中 vision 权重的全部 21 种命名模式。
// 333 个 key = 12 种 `blocks.N.*` 模式 × 27 个 block + 9 个 merger/patch/pos key。
const std::vector<std::string>& VisionNamesFromCheckpoint() {
  static const std::vector<std::string> kNames = {
      // model.visual.blocks.{0..26}.*（12 种模式，每个 27 个 block）
      "model.visual.blocks.0.attn.proj.bias",
      "model.visual.blocks.0.attn.proj.weight",
      "model.visual.blocks.0.attn.qkv.bias",
      "model.visual.blocks.0.attn.qkv.weight",
      "model.visual.blocks.0.mlp.linear_fc1.bias",
      "model.visual.blocks.0.mlp.linear_fc1.weight",
      "model.visual.blocks.0.mlp.linear_fc2.bias",
      "model.visual.blocks.0.mlp.linear_fc2.weight",
      "model.visual.blocks.0.norm1.bias",
      "model.visual.blocks.0.norm1.weight",
      "model.visual.blocks.0.norm2.bias",
      "model.visual.blocks.0.norm2.weight",
      // 塔顶 9 个非 block key
      "model.visual.merger.linear_fc1.bias",
      "model.visual.merger.linear_fc1.weight",
      "model.visual.merger.linear_fc2.bias",
      "model.visual.merger.linear_fc2.weight",
      "model.visual.merger.norm.bias",
      "model.visual.merger.norm.weight",
      "model.visual.patch_embed.proj.bias",
      "model.visual.patch_embed.proj.weight",
      "model.visual.pos_embed.weight",
  };
  return kNames;
}

// 真实 checkpoint 中 language 侧各分派分支各取一条（用于「不应被当成 vision/他类」的反例）。
// 注意本 checkpoint 的分支命名：hyper_connection 挂在 `attn_hyper_connection` /
// `mlp_hyper_connection`（不是 `attn.hyper_connection`）。
const std::vector<std::string>& LanguageNamesFromCheckpoint() {
  static const std::vector<std::string> kNames = {
      "model.language_model.embed_tokens.weight",
      "lm_head.weight",
      "model.language_model.layers.0.linear_attn.conv1d.weight",
      "model.language_model.layers.0.mlp.gate.weight",
      "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
      "model.language_model.layers.11.self_attn.q_proj.weight",
      "model.language_model.layers.11.self_attn.indexer.index_qk_proj.weight",
  };
  return kNames;
}

}  // namespace

// CPU fixture：纯配置状态（env + GlobalContext），无 device/nccl。
// 与 qwen3_5_weight_loader_test.cpp:878 的 Qwen35LoaderCpuBase 同构；
// 该基类定义在另一个 TU，无法跨文件复用，故此处最小复刻。
class Qwen4ExpLoaderCpuBase : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    env_ = Singleton<Environment>::GetInstance();
    env_->SetTensorParallelSize(1);
    context_ = std::make_shared<Context>();
    context_->global.reset(new GlobalContext(1, 1, 1, env_));

    auto cfg = std::make_shared<Qwen4ExpConfig>();
    cfg->num_layer = 2;
    cfg->moe = &cfg->moe_config;
    cfg->has_shared_experts = true;
    cfg->mhc = &cfg->mhc_config;  // 生产路径由 parser 回填，这里对齐
    model_config_ = cfg;

    // loader 构造时快照 pipeline_config_，必须先设 pipeline 再 Reload。
    SetPipeline(1, 0, false, 0, 1);
  }

  void TearDown() override { loader_.reset(); }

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
    Reload();
  }

  void Reload() { loader_ = std::make_shared<Qwen4ExpWeightLoader>(model_config_, env_, context_); }

  std::shared_ptr<Environment> env_;
  std::shared_ptr<Context> context_;
  std::shared_ptr<Qwen4ExpConfig> model_config_;
  std::shared_ptr<Qwen4ExpWeightLoader> loader_;
};

// ---------------------------------------------------------------------------
// T09: vision 权重过滤
// ---------------------------------------------------------------------------

// 谓词层面的正例：真实 checkpoint 的 21 种 vision 命名模式全部命中。
TEST_F(Qwen4ExpLoaderCpuBase, T09_IsVisionWeightMatchesAllCheckpointVisionNames) {
  for (const std::string& name : VisionNamesFromCheckpoint()) {
    EXPECT_TRUE(Qwen4ExpWeightLoader::IsVisionWeight(name)) << name;
  }
}

// 谓词层面的反例：真实 language 权重不得被判成 vision。
TEST_F(Qwen4ExpLoaderCpuBase, T09_IsVisionWeightRejectsLanguageNames) {
  for (const std::string& name : LanguageNamesFromCheckpoint()) {
    EXPECT_FALSE(Qwen4ExpWeightLoader::IsVisionWeight(name)) << name;
  }
}

// 谓词是子串匹配 `.visual.`，不是 `find("visual")`：名字里含 "visual" 但不是
// `.visual.` 段（如 `visual_proj`）不得命中。
TEST_F(Qwen4ExpLoaderCpuBase, T09_IsVisionWeightDoesNotMatchVisualSubstring) {
  EXPECT_FALSE(Qwen4ExpWeightLoader::IsVisionWeight("model.language_model.layers.0.visual_proj.weight"));
  EXPECT_FALSE(Qwen4ExpWeightLoader::IsVisionWeight("model.language_model.visual_proj.weight"));
  // 边界：`model.visual` 后必须跟 `.`（前缀子句 `find("model.visual.") == 0`）。
  EXPECT_FALSE(Qwen4ExpWeightLoader::IsVisionWeight("model.visual_encoder.proj.weight"));
}

// 本 checkpoint 的 333 个 vision key **全部**带 `model.visual.` 前缀，因此基类
// FilterWeightNames 的前缀规则（qwen3_5_moe_weight_loader.cpp:34-37）已经能覆盖它们；
// Qwen4Exp 覆写里 `find(".visual.") != npos` 那半句是为「vision 塔被塞进 language 前缀下」
// 这一类形态留的防御，本 checkpoint 上不可达。这里把该事实钉住：一旦上游改了命名，
// 断言会失败并提示重新评估，而不是静默失效。
TEST_F(Qwen4ExpLoaderCpuBase, T09_CheckpointVisionNamesAreAllPrefixFormSoOverrideIsDefensive) {
  for (const std::string& name : VisionNamesFromCheckpoint()) {
    EXPECT_TRUE(name.rfind("model.visual.", 0) == 0) << name;
  }
  // 防御子句仍须生效：合成一个「嵌在 language 前缀下」的名字，基类前缀规则抓不到。
  const std::string embedded = "model.language_model.visual.blocks.0.attn.qkv.weight";
  EXPECT_NE(embedded.rfind("model.visual.", 0), 0);
  EXPECT_TRUE(Qwen4ExpWeightLoader::IsVisionWeight(embedded));
}

// FilterWeightNames 整链：21 种 vision 名被删，真实 language 名全部保留（本 checkpoint
// 无 `mtp.*` 时）。MoE 侧 filter 无 dense 版的 embed/lm_head 收发路由，故 world=1 下
// embed_tokens / lm_head 都保留。
TEST_F(Qwen4ExpLoaderCpuBase, T09_FilterWeightNamesDropsOnlyVision) {
  std::vector<std::string> names = VisionNamesFromCheckpoint();
  const std::vector<std::string>& language = LanguageNamesFromCheckpoint();
  names.insert(names.end(), language.begin(), language.end());

  ASSERT_TRUE(loader_->FilterWeightNames(names).OK());

  EXPECT_EQ(names, language);
}

// FilterWeightNames 在 vision 之外不动 layer 范围外的**已规范化**名字（`model.layers.N`）。
TEST_F(Qwen4ExpLoaderCpuBase, FilterWeightNamesSlicesCanonicalLayerNames) {
  std::vector<std::string> names = {"model.layers.0.self_attn.q_proj.weight",
                                    "model.layers.1.mlp.gate_proj.weight",
                                    "model.layers.2.mlp.gate_proj.weight",
                                    "model.language_model.embed_tokens.weight"};
  ASSERT_TRUE(loader_->FilterWeightNames(names).OK());
  EXPECT_EQ(names, (std::vector<std::string>{"model.layers.0.self_attn.q_proj.weight",
                                             "model.layers.1.mlp.gate_proj.weight",
                                             "model.language_model.embed_tokens.weight"}));
}

// 记录当前事实（不是期望契约）：filter 阶段拿到的名字仍带 `model.language_model.` 前缀，
// 而 `GetLayerIdxFromName`（model_loader_utils.cpp:239）是 regex_match 全匹配，匹配不了
// 这种中缀形态 → layer_idx = -1 → **不做**层区间裁剪。前缀剥离发生在 FilterWeightNames
// **之后**（model_weight_loader.cpp:79，注释写明必须早于 GetCustomWeightMap）。
// 后果：PP>1 时（inference_engine.cpp:138 设置真实子区间）前缀形态的层范围外权重不会被
// 丢弃。这是 qwen3.5 系 loader 共有的既有行为（dense 版 :60 同款），非本次适配引入；
// 本模型当前验收只在 TP 下（PP=1 时区间为 [0, num_layer-1]，裁剪本就是 no-op），故未暴露。
// 该用例的作用是：一旦有人把剥离提前，行为变化会被显式看到。
TEST_F(Qwen4ExpLoaderCpuBase, PrefixedLayerNamesAreNotSlicedByFilterWeightNames) {
  SetPipeline(1, 0, false, 0, 0);  // 只留 layer 0
  std::vector<std::string> names = {"model.language_model.layers.3.mlp.gate.weight",
                                    "model.layers.3.mlp.gate.weight"};
  ASSERT_TRUE(loader_->FilterWeightNames(names).OK());
  EXPECT_EQ(names, (std::vector<std::string>{"model.language_model.layers.3.mlp.gate.weight"}));
}

// ---------------------------------------------------------------------------
// hyper_connection / PLE / QSA indexer / MTP fusion 分派
// ---------------------------------------------------------------------------

TEST_F(Qwen4ExpLoaderCpuBase, HyperConnectionNamesAreDispatched) {
  // layer 级（attn/mlp 两条 bank）+ 全局 mixer + MTP 同款结构。
  const std::vector<std::string> hits = {
      "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
      "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight",
      "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
      "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
      "model.language_model.layers.0.mlp_hyper_connection.hc_norm.weight",
      "model.language_model.layers.0.mlp_hyper_connection.block_inject_weight.weight",
      "model.language_model.hyper_connection_mixer.hc_norm.weight",
      "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
      "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
      "mtp.hyper_connection_mixer.hc_norm.weight",
      "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",
  };
  for (const std::string& name : hits) {
    EXPECT_TRUE(Qwen4ExpWeightLoader::IsHyperConnectionWeight(name)) << name;
  }
  for (const std::string& name : LanguageNamesFromCheckpoint()) {
    EXPECT_FALSE(Qwen4ExpWeightLoader::IsHyperConnectionWeight(name)) << name;
  }
}

TEST_F(Qwen4ExpLoaderCpuBase, PleNamesAreDispatched) {
  // 真实命名：`ple_layer_ids=[2]`（1-based）→ HF layer 1 挂 PLE。
  const std::vector<std::string> hits = {
      "model.language_model.layers.1.ple.key_proj.weight",
      "model.language_model.layers.1.ple.value_proj.weight",
      "model.language_model.layers.1.ple.norm_conv.weight",
      "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
      "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
      "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
  };
  for (const std::string& name : hits) {
    EXPECT_TRUE(Qwen4ExpWeightLoader::IsPleWeight(name)) << name;
  }
  // 分派键是 `.ple.` 段：不含该段的名字（含以 `ple_` 开头的）不得命中。
  EXPECT_FALSE(Qwen4ExpWeightLoader::IsPleWeight("model.language_model.layers.0.mlp.gate.weight"));
  EXPECT_FALSE(Qwen4ExpWeightLoader::IsPleWeight("model.language_model.layers.1.ple_embedding.shard_0.weight"));
  for (const std::string& name : LanguageNamesFromCheckpoint()) {
    EXPECT_FALSE(Qwen4ExpWeightLoader::IsPleWeight(name)) << name;
  }
}

TEST_F(Qwen4ExpLoaderCpuBase, QsaIndexerNamesAreDispatched) {
  // full_attention 层（本 checkpoint: 3,7,...,47）才带 indexer。
  const std::vector<std::string> hits = {
      "model.language_model.layers.11.self_attn.indexer.index_qk_proj.weight",
      "model.language_model.layers.11.self_attn.indexer.q_layernorm.weight",
      "model.language_model.layers.11.self_attn.indexer.k_layernorm.weight",
  };
  for (const std::string& name : hits) {
    EXPECT_TRUE(Qwen4ExpWeightLoader::IsQsaIndexerWeight(name)) << name;
  }
  // 同层的非 indexer 权重不得命中（`self_attn.q_norm` 含 "index"，但不在 `.indexer.` 段内）。
  EXPECT_FALSE(Qwen4ExpWeightLoader::IsQsaIndexerWeight("model.language_model.layers.11.self_attn.q_norm.weight"));
  EXPECT_FALSE(Qwen4ExpWeightLoader::IsQsaIndexerWeight("model.language_model.layers.11.self_attn.q_proj.weight"));
  EXPECT_FALSE(
      Qwen4ExpWeightLoader::IsQsaIndexerWeight("model.language_model.layers.11.self_attn.indexer_norm.weight"));
}

TEST_F(Qwen4ExpLoaderCpuBase, MtpFusionNamesAreExactMatchOnly) {
  EXPECT_TRUE(Qwen4ExpWeightLoader::IsMtpFusionWeight("mtp.fc_embedding.weight"));
  EXPECT_TRUE(Qwen4ExpWeightLoader::IsMtpFusionWeight("mtp.fc_hidden.weight"));
  // 基类认的是 qwen3.5 的 `mtp.fc.weight`（[H, 2H] eh_proj），本模型 checkpoint 中不存在，
  // 且这两个新名字必须**全等**匹配，避免误吞 `mtp.fc.weight` 之外的 mtp 权重。
  EXPECT_FALSE(Qwen4ExpWeightLoader::IsMtpFusionWeight("mtp.fc.weight"));
  EXPECT_FALSE(Qwen4ExpWeightLoader::IsMtpFusionWeight("mtp.layers.0.mlp.experts.0.gate_proj.weight"));
  EXPECT_FALSE(Qwen4ExpWeightLoader::IsMtpFusionWeight("model.language_model.layers.0.mlp.gate.weight"));
}

// MTP 权重（含 `mtp.hyper_connection_mixer.*` / `mtp.fc_embedding.weight`）只在
// 「MTP 开 + 本节点为采样节点」时保留。
TEST_F(Qwen4ExpLoaderCpuBase, MtpNamesAreKeptOnlyOnSamplingNodeWithMtpEnabled) {
  const std::vector<std::string> mtp_names = {"mtp.fc_embedding.weight", "mtp.fc_hidden.weight",
                                              "mtp.hyper_connection_mixer.hc_norm.weight",
                                              "mtp.layers.0.attn_hyper_connection.hc_norm.weight"};
  std::vector<std::string> names = mtp_names;
  names.push_back("model.language_model.embed_tokens.weight");
  ASSERT_TRUE(loader_->FilterWeightNames(names).OK());
  EXPECT_EQ(names, (std::vector<std::string>{"model.language_model.embed_tokens.weight"}));

  // world=1 + MTP 开：独立进程即采样节点 → 全部保留。
  SetPipeline(1, 0, true, 0, 1);
  names = mtp_names;
  names.push_back("model.language_model.embed_tokens.weight");
  ASSERT_TRUE(loader_->FilterWeightNames(names).OK());
  EXPECT_EQ(names.size(), mtp_names.size() + 1);
  EXPECT_EQ(names.front(), "mtp.fc_embedding.weight");
}

}  // namespace ksana_llm
