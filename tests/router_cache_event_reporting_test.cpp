/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <spawn.h>
#include <sys/wait.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <string>

#include "gtest/gtest.h"

extern char** environ;

namespace ksana_llm {
namespace {

TEST(RouterCacheEventReportingTest, RegisterAndReportViaMockAgent) {
  setenv("KSANA_BUILD_DIR", KSANA_TEST_BUILD_DIR, 1);

  std::string python = KSANA_TEST_PYTHON_EXECUTABLE;
  std::string module_flag = "-m";
  std::string pytest_mod = "pytest";
  std::string verbose = "-v";
  std::string noconf = "--noconftest";
  std::string script = std::string(KSANA_TEST_REPO_ROOT) + "/python/tests/test_router_cache_event_reporting.py";
  char* argv[] = {
      python.data(), module_flag.data(), pytest_mod.data(), verbose.data(), noconf.data(), script.data(), nullptr};

  pid_t pid = 0;
  const int spawn_error = posix_spawn(&pid, python.c_str(), nullptr, nullptr, argv, environ);
  ASSERT_EQ(spawn_error, 0) << "Could not launch " << script << ": " << std::strerror(spawn_error);

  int status = 0;
  pid_t waited;
  do {
    waited = waitpid(pid, &status, 0);
  } while (waited == -1 && errno == EINTR);
  const int wait_error = errno;
  ASSERT_EQ(waited, pid) << "Could not wait for " << script << ": " << std::strerror(wait_error);
  ASSERT_TRUE(WIFEXITED(status)) << script << " terminated abnormally with wait status " << status;
  EXPECT_EQ(WEXITSTATUS(status), 0) << script << " failed";
}

}  // namespace
}  // namespace ksana_llm
