/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "engine/inference_engine.h"

#include <memory>
#include <utility>

#include "configure/context.h"
#include "configure/environment.h"
#include "configure/global_context.h"
#include "connector/config.h"
#include "pd_v2/configure/pd_v2_runtime_config.h"
#include "tests/test.h"
#include "utils/channel.h"
#include "utils/request.h"
#include "utils/status.h"

namespace ksana_llm {

class InferenceEngineTest : public ::testing::Test {
 protected:
  void SetUp() override {}

  void TearDown() override {}
};

TEST_F(InferenceEngineTest, TestEngine) {
  // to do.
}

TEST_F(InferenceEngineTest, DetermineGlobalCacheFetcherRole) {
  // 不走 Initialize，避免拉模型；只验证 pd_v2 / V1 角色字符串。
  auto env = std::make_shared<Environment>();
  PipelineConfig pipeline;
  pipeline.world_size = 1;
  pipeline.node_rank = 0;
  env->SetPipelineConfig(pipeline);
  auto global = std::make_shared<GlobalContext>(1, 1, 1, env);
  global->InitDistributedConfig();
  auto context = std::make_shared<Context>();
  context->global = global;
  Channel<std::pair<Status, std::shared_ptr<Request>>> queue;
  InferenceEngine engine(queue, env, context);

  ConnectorConfig connector;
  EXPECT_EQ(engine.DetermineGlobalCacheFetcherRole(connector, false), "");

  PdV2RuntimeConfig pd_v2;
  pd_v2.is_pd_v2 = true;
  pd_v2.group_role = GroupRole::PREFILL;
  env->SetPdV2RuntimeConfig(pd_v2);
  EXPECT_EQ(engine.DetermineGlobalCacheFetcherRole(connector, false), "pd_v2_prefill");

  pd_v2.group_role = GroupRole::DECODE;
  env->SetPdV2RuntimeConfig(pd_v2);
  EXPECT_EQ(engine.DetermineGlobalCacheFetcherRole(connector, true), "pd_v2_decode");

  pd_v2.is_pd_v2 = false;
  env->SetPdV2RuntimeConfig(pd_v2);
  connector.group_role = GroupRole::PREFILL;
  EXPECT_EQ(engine.DetermineGlobalCacheFetcherRole(connector, true), "prefill");
  connector.group_role = GroupRole::DECODE;
  EXPECT_EQ(engine.DetermineGlobalCacheFetcherRole(connector, true), "decode");
  connector.group_role = GroupRole::NONE;
  EXPECT_EQ(engine.DetermineGlobalCacheFetcherRole(connector, true), "");
  EXPECT_EQ(engine.DetermineGlobalCacheFetcherRole(connector, false), "");
}

}  // namespace ksana_llm
