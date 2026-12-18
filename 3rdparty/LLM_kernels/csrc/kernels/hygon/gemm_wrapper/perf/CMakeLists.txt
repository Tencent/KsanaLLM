# Copyright 2026 Tencent Inc.  All rights reserved.
# Standalone performance microbenchmark for hipBLASLt GEMM wrapper; enabled by WITH_STANDALONE_TEST.

add_executable(gemm_perf gemm_perf.hip)
set_property(TARGET gemm_perf PROPERTY POSITION_INDEPENDENT_CODE ON)
target_link_libraries(gemm_perf
  PRIVATE
    llm_kernels_hygon_kernel_gemm_wrapper
    -lhipblaslt
    -lamdhip64)

if(WITH_TESTING)
  add_test(NAME hygon_gemm_perf_self_test COMMAND gemm_perf --self-test)
endif()
