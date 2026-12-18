# Copyright 2026 Tencent Inc.  All rights reserved.

file(GLOB_RECURSE EMBEDDING_SRCS *.hip)
list(FILTER EMBEDDING_SRCS EXCLUDE REGEX ".*test\\.hip")
add_library(llm_kernels_hygon_kernel_embedding STATIC ${EMBEDDING_SRCS})
set_property(TARGET llm_kernels_hygon_kernel_embedding PROPERTY POSITION_INDEPENDENT_CODE ON)
