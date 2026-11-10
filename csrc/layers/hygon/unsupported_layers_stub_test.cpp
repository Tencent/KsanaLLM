/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/attn_res_layer.h"
#include "layers/flash_dsv4_attention_layer.h"
#include "layers/gated_deltanet_layer.h"
#include "layers/mla_output_gate_layer.h"
#include "modules/attention/gated_deltanet_attention.h"
#include "tests/test.h"
#include "utils/memory_utils.h"

namespace ksana_llm {
namespace {

class HygonUnsupportedLayerTest : public testing::Test {
 protected:
  void SetUp() override {
    context_ = std::make_shared<Context>();
    context_->global = std::make_shared<GlobalContext>(1, 1, 1, Singleton<Environment>::GetInstance());
  }

  RuntimeConfig runtime_;
  std::shared_ptr<Context> context_;
};

TEST_F(HygonUnsupportedLayerTest, UnusedAttentionGateCanInitializeButCannotPublishOutput) {
  MlaOutputGateLayer gate;
  ASSERT_TRUE(gate.Init({}, runtime_, context_, 0).OK());
  Tensor output;
  EXPECT_FALSE(gate.Forward(nullptr, nullptr, &output, {}).OK());
  EXPECT_TRUE(output.shape.empty());
}

TEST_F(HygonUnsupportedLayerTest, OptionalAttentionResidualRejectsAtExecution) {
  AttnResLayer layer;
  ASSERT_TRUE(layer.Init({}, runtime_, context_, 0).OK());
  Tensor output;
  EXPECT_ANY_THROW(layer.Forward(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &output, false, {}));
  EXPECT_TRUE(output.shape.empty());
}

TEST_F(HygonUnsupportedLayerTest, Dsv4AndLinearAttentionDoNotReportSuccessfulComputation) {
  FlashDsv4AttentionLayer dsv4;
  GatedDeltaNetLayer linear;
  ASSERT_TRUE(dsv4.Init({}, runtime_, context_, 0).OK());
  ASSERT_TRUE(linear.Init({}, runtime_, context_, 0).OK());
  Tensor output;
  EXPECT_ANY_THROW(dsv4.Forward({}, &output));
  EXPECT_ANY_THROW(linear.ForwardPrefill({}, &output, {}));
  EXPECT_TRUE(output.shape.empty());
}

TEST_F(HygonUnsupportedLayerTest, AddressListCopiesAreEmptyNoOpsOrExplicitlyUnsupported) {
  Stream stream;
  Tensor source;
  Tensor destination;
  EXPECT_NO_THROW(BatchMemoryD2D(source, destination, 0, 0, 8, stream));
  source.shape = {1};
  EXPECT_NO_THROW(BatchMemoryD2D(source, destination, 0, 0, 0, stream));
  EXPECT_ANY_THROW(BatchMemoryD2D(source, destination, 0, 0, 8, stream));
}

TEST_F(HygonUnsupportedLayerTest, UnimplementedGdnModuleCannotPublishAnIncompleteLayer) {
  LayerCreationContext creation_context;
  creation_context.context = context_;
  creation_context.runtime_config = runtime_;
  ModelCreationConfig creation_config;
  EXPECT_ANY_THROW(GatedDeltaNetAttention(0, creation_context, creation_config));
}

}  // namespace
}  // namespace ksana_llm
