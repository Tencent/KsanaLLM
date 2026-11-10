# Copyright 2026 Tencent Inc.  All rights reserved.

file(GLOB_RECURSE GEMM_WRAPPER_SRCS *.hip)
list(FILTER GEMM_WRAPPER_SRCS EXCLUDE REGEX ".*test\\.hip")
list(FILTER GEMM_WRAPPER_SRCS EXCLUDE REGEX ".*/perf/.*")
add_library(llm_kernels_hygon_kernel_gemm_wrapper STATIC ${GEMM_WRAPPER_SRCS})
set_property(TARGET llm_kernels_hygon_kernel_gemm_wrapper PROPERTY POSITION_INDEPENDENT_CODE ON)
target_link_libraries(llm_kernels_hygon_kernel_gemm_wrapper PUBLIC -lhipblaslt -lhipblas)

if(WITH_STANDALONE_TEST)
  add_subdirectory(perf)
endif()
