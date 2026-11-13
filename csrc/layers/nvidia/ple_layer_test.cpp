/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

// PleLayer 几何 lockstep 单测（遗留 6「缺 ple_layer_test.cpp」+ 遗留 11「PLE 几何
// 硬编码、无运行时校验」）。
//
// 纯 CPU：`PleLayer::Init` 只做参数校验 + 日志，不碰 CUDA / device / 权重，
// 与 `qwen4_exp_weight_loader_test.cpp`（T09）的 CPU fixture 同构。
//
// 被测契约：PLE 的 kernel 把几何烘成编译期常量（`ple_kernels.h` 的 kPle*），
// kernel 入口不收几何参数；而 layer 的每张张量都按 config 尺寸开。二者不一致时
// kernel 不会报错——只会静默算错（conv state 更会越界）。所以 `Init` 逐项比对后
// 必须 fail loud，本文件把这个契约钉住：正例必须过，每一项几何都必须能单独被拒。
//
// 正例数值取自真实 checkpoint `/data1/models/Qwen3.8-Flash-Next-FP8/config.json`
// 的 text_config（hidden_size 2560 / hc_count 4 / ngram_size 3 / heads_per_ngram 8 /
// ple_conv_kernel_size 4 / ple_embed_dim 2560 / rms_norm_eps 1e-06 / eos 248044），
// 不是手编样例；ngram_heads 16 = (ngram_size - 1) * heads_per_ngram 由
// `qwen4_exp_config_parser.cpp:53` 派生。
//
// 断言口径：10 项检查里有 3 项（ple_embed_dim / ngram_heads、hc_count * hidden_size、
// (conv_kernel-1) * ngram_size）在前两项被钉住后即恒等——它们不是冗余，而是钉住
// kPle* **常量之间的自洽**（kPleEmbedCols / kPleConvChannels 是字面量，
// kPleConvStateLen 由头文件派生）：改常量而忘了另一头时它们才会响。故下表只对
// 可单独触发的 7 项做变更，另 3 项由常量自洽性覆盖（见 EachDerivedConstantIsConsistent）。
//
// 覆盖边界（有意留白）：`conv_state` 形状检查在 `ForwardProjection` 里，需要 device
// 与权重，属 GPU fixture；本文件只锁 `Init` 这一层的几何契约。

#include <gtest/gtest.h>

#include <any>
#include <cstdint>
#include <filesystem>  // NOLINT
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "configure/context.h"
#include "configure/environment.h"
#include "configure/global_context.h"
#include "csrc/kernels/nvidia/others/sglang/main/qwen4_exp_ple/ple_kernels.h"
#include "layers/ple_layer.h"
#include "models/qwen4_exp/qwen4_exp_config.h"
#include "utils/logger.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace {

namespace qwen4_exp = llm_kernels::nvidia::qwen4_exp;

// `PleLayer::Init` 的 parameters 位置（顺序即契约，`ple_layer.h` 有同样一份注释）。
enum ParamIdx : size_t {
  kIdxHcCount = 0,
  kIdxHiddenSize,
  kIdxEmbedDim,
  kIdxNgramHeads,
  kIdxRmsEps,
  kIdxEosTokenId,
  kIdxNgramSize,
  kIdxHeadsPerNgram,
  kIdxConvKernel,
  kNumParams,
};

// 真实 checkpoint 的 PLE 几何（见文件头）。
constexpr uint32_t kProdHcCount = 4u;
constexpr uint32_t kProdHiddenSize = 2560u;
constexpr uint32_t kProdEmbedDim = 2560u;
constexpr uint32_t kProdNgramHeads = 16u;
constexpr float kProdRmsEps = 1e-6f;
constexpr int64_t kProdEosTokenId = 248044;
constexpr uint32_t kProdNgramSize = 3u;
constexpr uint32_t kProdHeadsPerNgram = 8u;
constexpr uint32_t kProdConvKernel = 4u;

std::vector<std::any> ProductionParams() {
  return {kProdHcCount,          kProdHiddenSize, kProdEmbedDim,    kProdNgramHeads,   kProdRmsEps,
          kProdEosTokenId,       kProdNgramSize,  kProdHeadsPerNgram, kProdConvKernel};
}

// 真实 checkpoint 的 config.json（跑真权重时用的那一份）。
constexpr char kRealCheckpointConfig[] = "/data1/models/Qwen3.8-Flash-Next-FP8/config.json";

}  // namespace

class PleLayerGeometryTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    env_ = Singleton<Environment>::GetInstance();
    env_->SetTensorParallelSize(1);
    context_ = std::make_shared<Context>();
    context_->global.reset(new GlobalContext(1, 1, 1, env_));
  }

  // Init 通过则返回空串；几何不符时 KLLM_CHECK_WITH_INFO -> std::runtime_error，取回消息。
  std::string InitMessage(const std::vector<std::any>& params) {
    PleLayer layer;
    try {
      layer.Init(params, RuntimeConfig(), context_, 0);
    } catch (const std::exception& e) {
      return e.what();
    }
    return std::string();
  }

  // 断言该参数组合被拒，且消息点名了出错的 config 字段与 kernel 常量。
  void ExpectRejected(const std::vector<std::any>& params, const char* field, const char* constant) {
    const std::string msg = InitMessage(params);
    EXPECT_FALSE(msg.empty()) << "expected Init to reject this geometry, but it returned OK";
    EXPECT_NE(msg.find(field), std::string::npos) << "message should name the config field; got: " << msg;
    EXPECT_NE(msg.find(constant), std::string::npos) << "message should name the kernel constant; got: " << msg;
  }

  std::shared_ptr<Environment> env_;
  std::shared_ptr<Context> context_;
};

// ---------------------------------------------------------------------------
// 正例：生产几何必须通过（否则本文件之外的所有 PLE 路径都会起不来）
// ---------------------------------------------------------------------------

TEST_F(PleLayerGeometryTest, ProductionGeometryPassesTheLockstepCheck) {
  EXPECT_EQ(InitMessage(ProductionParams()), "") << "the checkpoint's own PLE geometry must pass Init";
}

// ---------------------------------------------------------------------------
// 反例：每一项可单独触发的几何都必须被拒（变异式断言，非空洞）
// ---------------------------------------------------------------------------

TEST_F(PleLayerGeometryTest, KernelGeometryMismatchesAreRejected) {
  struct Case {
    size_t idx;
    std::any bad;
    const char* field;
    const char* constant;
  };
  const std::vector<Case> cases = {
      {kIdxHcCount, static_cast<uint32_t>(5u), "hc_count", "kPleHcCount"},
      {kIdxHiddenSize, static_cast<uint32_t>(2048u), "hidden_size", "kPleHiddenSize"},
      {kIdxEmbedDim, static_cast<uint32_t>(1280u), "ple_embed_dim", "kPleEmbedDim"},
      {kIdxNgramHeads, static_cast<uint32_t>(32u), "ngram_heads", "kPleNgramHeads"},
      {kIdxNgramSize, static_cast<uint32_t>(4u), "ngram_size", "kPleNgramSize"},
      {kIdxHeadsPerNgram, static_cast<uint32_t>(4u), "heads_per_ngram", "kPleHeadsPerNgram"},
      {kIdxConvKernel, static_cast<uint32_t>(2u), "ple_conv_kernel_size", "kPleConvKernel"},
  };

  for (const Case& c : cases) {
    std::vector<std::any> params = ProductionParams();
    params[c.idx] = c.bad;
    SCOPED_TRACE(std::string("mutating parameter index ") + std::to_string(c.idx));
    ExpectRejected(params, c.field, c.constant);
  }
}

// 参数个数也是契约：Init 从 6 个扩到 9 个（新增三项纯几何），少传必须当场报错，
// 不能让缺省的 0 悄悄进比较（0 会被判成几何不符，但错误信息指向 config 而非调用方）。
TEST_F(PleLayerGeometryTest, WrongParameterCountIsRejected) {
  std::vector<std::any> short_params = ProductionParams();
  short_params.resize(6);
  const std::string msg = InitMessage(short_params);
  EXPECT_NE(msg.find("9 parameters"), std::string::npos) << "got: " << msg;
}

// 派生项在两次钉住后恒等，但常量本身可能被改歪：kPleEmbedCols 是字面量 160，
// 必须等于 kPleEmbedDim / kPleNgramHeads；kPleConvChannels 同理。
TEST_F(PleLayerGeometryTest, EachDerivedConstantIsConsistent) {
  EXPECT_EQ(qwen4_exp::kPleEmbedDim / qwen4_exp::kPleNgramHeads, qwen4_exp::kPleEmbedCols);
  EXPECT_EQ(qwen4_exp::kPleHcCount * qwen4_exp::kPleHiddenSize, qwen4_exp::kPleConvChannels);
  EXPECT_EQ((qwen4_exp::kPleConvKernel - 1) * qwen4_exp::kPleConvDilation, qwen4_exp::kPleConvStateLen);
  // ngram_heads 是 config 的派生量，两条路径必须落到同一个数。
  EXPECT_EQ((kProdNgramSize - 1) * kProdHeadsPerNgram, kProdNgramHeads);
  EXPECT_EQ(kProdNgramHeads, qwen4_exp::kPleNgramHeads);
}

// ---------------------------------------------------------------------------
// 真实 checkpoint：config.json 的 PLE 几何必须与烘死的常量一致
// ---------------------------------------------------------------------------

// 缺键时按 PleConfig 的默认值算（parser 的 value(...) 默认值与结构体默认值一致），
// 这样本测试不重复实现一份默认值。
TEST_F(PleLayerGeometryTest, RealCheckpointConfigMatchesBakedGeometry) {
  if (!std::filesystem::exists(kRealCheckpointConfig)) {
    GTEST_SKIP() << "real checkpoint config not present at " << kRealCheckpointConfig;
  }
  const auto root = nlohmann::json::parse(std::ifstream(kRealCheckpointConfig));
  const auto& tc = root.contains("text_config") ? root["text_config"] : root;

  const PleConfig ple_defaults;
  const HyperConnectionConfig hc_defaults;
  const uint32_t ngram_size = tc.value("ngram_size", ple_defaults.ngram_size);
  const uint32_t heads_per_ngram = tc.value("heads_per_ngram", ple_defaults.heads_per_ngram);
  const uint32_t conv_kernel = tc.value("ple_conv_kernel_size", ple_defaults.ple_conv_kernel_size);
  const uint32_t hc_count = tc.value("hc_count", hc_defaults.hc_count);
  const uint32_t hidden_size = tc.value("hidden_size", 0u);
  // ple_embed_dim 的 parser 默认值就是 hidden_units（qwen4_exp_config_parser.cpp:61）。
  const uint32_t embed_dim = tc.value("ple_embed_dim", hidden_size);
  EXPECT_EQ(hidden_size, qwen4_exp::kPleHiddenSize);
  EXPECT_EQ(embed_dim, qwen4_exp::kPleEmbedDim);

  EXPECT_EQ(ngram_size, qwen4_exp::kPleNgramSize);
  EXPECT_EQ(heads_per_ngram, qwen4_exp::kPleHeadsPerNgram);
  EXPECT_EQ(conv_kernel, qwen4_exp::kPleConvKernel);
  EXPECT_EQ((ngram_size - 1) * heads_per_ngram, qwen4_exp::kPleNgramHeads);

  // 用真实 config 的几何跑一遍 Init（eps/eos 与几何无关，仍取正例值）：
  // 这一条把「真实 checkpoint -> Init」串起来，上面的逐项断言与下面这张变更表则
  // 证明 Init 的比较本身不是空过。
  std::vector<std::any> params = ProductionParams();
  params[kIdxHcCount] = hc_count;
  params[kIdxHiddenSize] = hidden_size;
  params[kIdxEmbedDim] = embed_dim;
  params[kIdxNgramHeads] = (ngram_size - 1) * heads_per_ngram;
  params[kIdxNgramSize] = ngram_size;
  params[kIdxHeadsPerNgram] = heads_per_ngram;
  params[kIdxConvKernel] = conv_kernel;
  EXPECT_EQ(InitMessage(params), "");
}

}  // namespace ksana_llm
