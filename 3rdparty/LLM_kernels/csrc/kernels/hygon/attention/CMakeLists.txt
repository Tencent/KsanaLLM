# Copyright 2026 Tencent Inc.  All rights reserved.

file(GLOB_RECURSE ATTENTION_SRCS *.hip)
list(FILTER ATTENTION_SRCS EXCLUDE REGEX ".*test\\.hip")
add_library(llm_kernels_hygon_kernel_attention STATIC ${ATTENTION_SRCS})
set_property(TARGET llm_kernels_hygon_kernel_attention PROPERTY POSITION_INDEPENDENT_CODE ON)
