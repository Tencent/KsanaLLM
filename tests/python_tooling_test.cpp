/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/

#include <spawn.h>
#include <sys/wait.h>

#include <cerrno>
#include <cstring>
#include <string>

#include "gtest/gtest.h"

extern char** environ;

namespace ksana_llm {
namespace {

void ExpectPythonTestPasses(const char* test_file) {
  std::string python = KSANA_TEST_PYTHON_EXECUTABLE;
  std::string script = std::string(KSANA_TEST_SCRIPT_DIR) + "/" + test_file;
  char no_bytecode[] = "-B";
  char* argv[] = {python.data(), no_bytecode, script.data(), nullptr};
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

TEST(PythonToolingTest, CustomAllReduceIpcLauncher) {
  ExpectPythonTestPasses("test_custom_all_reduce_ipc_launcher.py");
}

TEST(PythonToolingTest, ExistingSubmoduleValidation) {
  ExpectPythonTestPasses("test_existing_submodule.py");
}

TEST(PythonToolingTest, MockRouterAgentVerification) {
  ExpectPythonTestPasses("test_mock_router_agent.py");
}

}  // namespace
}  // namespace ksana_llm
