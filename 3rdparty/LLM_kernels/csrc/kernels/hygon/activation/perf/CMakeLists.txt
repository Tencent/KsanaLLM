# Copyright 2026 Tencent Inc.  All rights reserved.
# Standalone performance microbenchmark for SiluMul kernels; enabled by WITH_STANDALONE_TEST.

add_executable(silu_mul_perf silu_mul_perf.hip)
set_property(TARGET silu_mul_perf PROPERTY POSITION_INDEPENDENT_CODE ON)
target_link_libraries(silu_mul_perf
  PRIVATE
    llm_kernels_hygon_kernel_activation
    llm_kernels_hygon_utils
    -lamdhip64)
