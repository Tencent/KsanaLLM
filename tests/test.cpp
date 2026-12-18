/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "tests/test.h"

#include <pybind11/embed.h>

#include "configure/env_setup.h"
#include "utils/utils.h"

namespace py = pybind11;

// Keep alive this python interpreter during the whole test process.
class PythonEnvironment : public testing::Environment {
 public:
  virtual ~PythonEnvironment() = default;

  virtual void SetUp() { py::initialize_interpreter(); }

  virtual void TearDown() { py::finalize_interpreter(); }
};

int main(int argc, char** argv) {
#ifdef ENABLE_KUNLUN
  // Module/model tests share this entry point and can use dual-launch attention.
  // Set XRE queue defaults before Python or any test initializes the runtime.
  if (!ksana_llm::IsEnvEnabled("KSANA_DISABLE_HYBRID_ATTN_DUAL_LAUNCH")) {
    setenv("XPU_DUAL_LAUNCH_RESERVE_HWQ", "1", /*overwrite=*/0);
    setenv("CUDA_DEVICE_MAX_CONNECTIONS", "8", /*overwrite=*/0);
  }
#endif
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
