# Copyright 2026 Tencent Inc.  All rights reserved.

file(GLOB_RECURSE ASSEMBLE_SRCS *.hip)
list(FILTER ASSEMBLE_SRCS EXCLUDE REGEX ".*test\\.hip")
add_library(llm_kernels_hygon_kernel_assemble STATIC ${ASSEMBLE_SRCS})
set_property(TARGET llm_kernels_hygon_kernel_assemble PROPERTY POSITION_INDEPENDENT_CODE ON)
