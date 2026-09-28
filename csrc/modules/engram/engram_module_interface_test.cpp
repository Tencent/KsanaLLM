/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/engram/engram_module.h"

#include <type_traits>

#include "tests/test.h"

namespace ksana_llm {
namespace {

// The facade is handed to the model-integration owner before its implementation lands, so
// this file pins down the parts of the contract the compiler can check: that the header
// stands on its own, and that the object really is non-copyable.
//
// It deliberately never constructs an EngramModule or calls a method: that would need
// engram_module.cpp, which does not exist yet.

static_assert(std::is_default_constructible_v<EngramModule>,
              "EngramModule must be default constructible so Init can take the creation context");
static_assert(!std::is_copy_constructible_v<EngramModule>,
              "copying would duplicate worker threads and device buffers");
static_assert(!std::is_copy_assignable_v<EngramModule>, "copying would duplicate worker threads and device buffers");
static_assert(!std::is_move_constructible_v<EngramModule>,
              "moving would leave the source holding a dangling implementation pointer");

TEST(EngramModuleInterfaceTest, StepRequestDefaultsDescribeAnEmptyRequest) {
  EngramStepRequest request;
  EXPECT_EQ(request.req_id, 0);
  EXPECT_EQ(request.token_ids, nullptr);
  EXPECT_EQ(request.token_num, 0u);
  EXPECT_EQ(request.start_pos, 0u);
  EXPECT_EQ(request.history, nullptr);
  EXPECT_EQ(request.history_size, 0u);
}

TEST(EngramModuleInterfaceTest, ReportsDefaultsBeforeInit) {
  EngramModule module;
  EXPECT_FALSE(module.IsInitialized());
  EXPECT_FALSE(module.HasLayer(1));
  EXPECT_EQ(module.num_layers(), 0u);
  EXPECT_EQ(module.n_hash_cols(), 0u) << "these are logged while diagnosing a failed startup";
  EXPECT_FALSE(module.embed_on_device());
}

TEST(EngramModuleInterfaceTest, RejectsAddLayerBeforeInit) {
  EngramModule module;
  EngramLayerWeights weights;
  EXPECT_FALSE(module.AddLayer(1, weights).OK());
}

TEST(EngramModuleInterfaceTest, EndStepIsIdempotent) {
  EngramModule module;
  EXPECT_TRUE(module.EndStep().OK());
  EXPECT_TRUE(module.EndStep().OK()) << "a failed ApplyLayer must not wedge the step loop";
}

TEST(EngramModuleInterfaceTest, ConfigDefaultsToHostResidentTables) {
  EngramModuleConfig config;
  EXPECT_FALSE(config.embed_on_device) << "host is the safe default: the tables are ~98GB each";
  EXPECT_GT(config.gather_thread_num, 0);
  EXPECT_TRUE(config.meta_spec.layer_ids.empty()) << "layer ids come from config.json";
}

}  // namespace
}  // namespace ksana_llm
