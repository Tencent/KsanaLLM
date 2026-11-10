# Copyright 2026 Tencent Inc.  All rights reserved.

file(GLOB_RECURSE PERMUTE_SRCS *.hip)
list(FILTER PERMUTE_SRCS EXCLUDE REGEX ".*test\\.hip")
add_library(llm_kernels_hygon_kernel_permute STATIC ${PERMUTE_SRCS})
set_property(TARGET llm_kernels_hygon_kernel_permute PROPERTY POSITION_INDEPENDENT_CODE ON)
