/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <gtest/gtest.h>

#include "ksana_llm/batch_manager/batch_manager.h"
#include "ksana_llm/helpers/block_manager_test_helper.h"
#include "ksana_llm/helpers/environment_test_helper.h"

using namespace ksana_llm;

class BatchManagerTest : public testing::Test {
 protected:
  void SetUp() override {
    std::string config_file = GetTestConfigFile();
    Singleton<Environment>::GetInstance()->ParseConfig(config_file);
    InitTestBlockManager(Singleton<Environment>::GetInstance().get());
    context_ = std::make_shared<Context>(1, 1);
    batch_manager_ = std::make_unique<BatchManager>(context_);
  }

 protected:
  std::shared_ptr<Context> context_ = nullptr;
  std::shared_ptr<BatchManager> batch_manager_ = nullptr;
};

TEST_F(BatchManagerTest, HiddenUnitBufferTest) {
  InitializeHiddenUnitBufferPool();
  HiddenUnitDeviceBuffer *hidden_unit_buffer = nullptr;

  hidden_unit_buffer = GetHiddenUnitBufferPool()->GetDeviceBuffer();
  EXPECT_TRUE(hidden_unit_buffer != nullptr);

  SetCurrentHiddenUnitBuffer(hidden_unit_buffer);
  EXPECT_TRUE(GetCurrentHiddenUnitBuffer() == hidden_unit_buffer);

  GetHiddenUnitBufferPool()->FreeDeviceBuffer(hidden_unit_buffer);
  EXPECT_TRUE(GetHiddenUnitBufferPool()->GetDeviceBuffer() == hidden_unit_buffer);

  GetHiddenUnitBufferPool()->Stop();
  DestroyHiddenUnitBufferPool();
  EXPECT_TRUE(GetHiddenUnitBufferPool() == nullptr);
}
