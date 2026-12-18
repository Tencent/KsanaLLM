# Copyright 2026 Tencent Inc. All rights reserved.

file(GLOB_RECURSE ALL_GATHER_SRCS *.cu)
list(FILTER ALL_GATHER_SRCS EXCLUDE REGEX ".*test.cu")
add_library(llm_kernels_nvidia_kernel_all_gather STATIC ${ALL_GATHER_SRCS})
set_property(TARGET llm_kernels_nvidia_kernel_all_gather PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET llm_kernels_nvidia_kernel_all_gather PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
target_link_libraries(llm_kernels_nvidia_kernel_all_gather PUBLIC
  llm_kernels_nvidia_kernel_all_reduce llm_kernels_nvidia_utils)

# for test
file(GLOB_RECURSE ALL_GATHER_TEST_SRCS *test.cu)
cc_test(llm_kernels_nvidia_kernel_custom_all_gather_test SRCS ${ALL_GATHER_TEST_SRCS} DEPS
  llm_kernels_nvidia_utils
  llm_kernels_nvidia_kernel_all_gather)
