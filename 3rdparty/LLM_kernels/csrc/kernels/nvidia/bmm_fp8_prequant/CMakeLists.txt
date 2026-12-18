# Copyright 2026 Tencent Inc.  All rights reserved.

file(GLOB_RECURSE BMM_FP8_PREQUANT_SRCS *.cu)
list(FILTER BMM_FP8_PREQUANT_SRCS EXCLUDE REGEX ".*test.cu")
add_library(llm_kernels_nvidia_kernel_bmm_fp8_prequant STATIC ${BMM_FP8_PREQUANT_SRCS})
set_property(TARGET llm_kernels_nvidia_kernel_bmm_fp8_prequant PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET llm_kernels_nvidia_kernel_bmm_fp8_prequant PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
target_link_libraries(llm_kernels_nvidia_kernel_bmm_fp8_prequant PUBLIC -lcudart ${CUDA_LIBRARIES})
