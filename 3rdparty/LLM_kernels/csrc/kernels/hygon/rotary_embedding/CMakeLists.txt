# Copyright 2026 Tencent Inc.  All rights reserved.

file(GLOB_RECURSE ROTARY_EMBEDDING_SRCS *.hip)
list(FILTER ROTARY_EMBEDDING_SRCS EXCLUDE REGEX ".*test\\.hip")
add_library(llm_kernels_hygon_kernel_rotary_embedding STATIC ${ROTARY_EMBEDDING_SRCS})
set_property(TARGET llm_kernels_hygon_kernel_rotary_embedding PROPERTY POSITION_INDEPENDENT_CODE ON)
