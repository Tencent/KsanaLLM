# Copyright 2026 Tencent Inc.  All rights reserved.

file(GLOB_RECURSE ACTIVATION_SRCS *.hip)
list(FILTER ACTIVATION_SRCS EXCLUDE REGEX ".*test\\.hip")
list(FILTER ACTIVATION_SRCS EXCLUDE REGEX ".*/perf/.*")
add_library(llm_kernels_hygon_kernel_activation STATIC ${ACTIVATION_SRCS})
set_property(TARGET llm_kernels_hygon_kernel_activation PROPERTY POSITION_INDEPENDENT_CODE ON)

if(WITH_STANDALONE_TEST)
  add_subdirectory(perf)
endif()
