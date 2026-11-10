# Copyright 2026 Tencent Inc.  All rights reserved.

file(GLOB_RECURSE ARITHMETIC_SRCS *.hip)
list(FILTER ARITHMETIC_SRCS EXCLUDE REGEX ".*test\\.hip")
add_library(llm_kernels_hygon_kernel_arithmetic STATIC ${ARITHMETIC_SRCS})
set_property(TARGET llm_kernels_hygon_kernel_arithmetic PROPERTY POSITION_INDEPENDENT_CODE ON)
