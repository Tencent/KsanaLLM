# Copyright 2026 Tencent Inc.  All rights reserved.

file(GLOB_RECURSE ADD_SRCS *.hip)
list(FILTER ADD_SRCS EXCLUDE REGEX ".*test\\.hip")
add_library(llm_kernels_hygon_kernel_add STATIC ${ADD_SRCS})
set_property(TARGET llm_kernels_hygon_kernel_add PROPERTY POSITION_INDEPENDENT_CODE ON)
