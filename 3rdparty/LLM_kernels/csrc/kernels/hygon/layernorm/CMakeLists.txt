# Copyright 2026 Tencent Inc.  All rights reserved.

file(GLOB_RECURSE LAYERNORM_SRCS *.hip)
list(FILTER LAYERNORM_SRCS EXCLUDE REGEX ".*test\\.hip")
add_library(llm_kernels_hygon_kernel_layernorm STATIC ${LAYERNORM_SRCS})
set_property(TARGET llm_kernels_hygon_kernel_layernorm PROPERTY POSITION_INDEPENDENT_CODE ON)
