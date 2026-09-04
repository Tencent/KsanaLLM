/* Copyright 2025 Tencent Inc.  All rights reserved.
 * ==============================================================================*/

#include "utils/utils.h"

#include "tests/test.h"

namespace ksana_llm {

TEST(TestEnvSetting, BasicTest) {
  const char* envName = "KLLM_TEST_ENV_SETTING";

  unsetenv(envName);
  EXPECT_TRUE(GetEnvAsPositiveInt(envName, 10) == 10);

  setenv(envName, "-10", 1);
  EXPECT_TRUE(GetEnvAsPositiveInt(envName, 10) == 0);

  setenv(envName, "10", 1);
  EXPECT_TRUE(GetEnvAsPositiveInt(envName, 0) == 10);

  setenv(envName, "abc", 1);
  EXPECT_TRUE(GetEnvAsPositiveInt(envName, 10) == 10);

  setenv(envName, "1000000000000000000000000", 1);
  EXPECT_TRUE(GetEnvAsPositiveInt(envName, 10) == 10);
}

TEST(TestEnvSetting, BooleanFlag) {
  const char* env_name = "KLLM_TEST_BOOLEAN_ENV_SETTING";

  unsetenv(env_name);
  EXPECT_FALSE(IsEnvEnabled(env_name));

  for (const char* enabled : {"1", "true", "True", "yes", "Yes"}) {
    setenv(env_name, enabled, 1);
    EXPECT_TRUE(IsEnvEnabled(env_name)) << enabled;
  }
  for (const char* disabled : {"", "0", "false", "no"}) {
    setenv(env_name, disabled, 1);
    EXPECT_FALSE(IsEnvEnabled(env_name)) << disabled;
  }

  unsetenv(env_name);
}

}  // namespace ksana_llm
