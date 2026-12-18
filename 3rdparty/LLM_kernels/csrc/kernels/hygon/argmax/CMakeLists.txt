# Copyright 2026 Tencent Inc.  All rights reserved.

file(GLOB_RECURSE ARGMAX_SRCS *.hip)
list(FILTER ARGMAX_SRCS EXCLUDE REGEX ".*test\\.hip")
add_library(llm_kernels_hygon_kernel_argmax STATIC ${ARGMAX_SRCS})
set_property(TARGET llm_kernels_hygon_kernel_argmax PROPERTY POSITION_INDEPENDENT_CODE ON)
