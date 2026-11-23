/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "tests/test.h"

#include <pybind11/embed.h>

#include "configure/env_setup.h"

namespace py = pybind11;

// Keep alive this python interpreter during the whole test process.
class PythonEnvironment : public testing::Environment {
 public:
  virtual ~PythonEnvironment() = default;

  virtual void SetUp() { py::initialize_interpreter(); }

  virtual void TearDown() { py::finalize_interpreter(); }
};

int main(int argc, char** argv) {
  // Inject platform-level unconditional env defaults before any test runs.
  // Tests that allocate/memset device memory directly (without going through
  // Environment::ParseConfig, which is the production path that calls
  // SetupRuntimeEnv) would otherwise miss them — on Kunlun this injects
  // CUDART_DUMMY_REGISTER so compat Runtime-API memset tolerates 801.
  // No-op on non-Kunlun platforms. See docs/kunlun/cuda_compat_memset.md.
  ksana_llm::SetupDefaultRuntimeEnv();

  // Layer defaults (5-20 iterations per shape) make tactic search dominate the suites; 3 picks the same tactics.
  setenv("QUANT_PROFILE", "3", 1);

  PythonEnvironment* env = new PythonEnvironment();
  testing::AddGlobalTestEnvironment(env);
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
