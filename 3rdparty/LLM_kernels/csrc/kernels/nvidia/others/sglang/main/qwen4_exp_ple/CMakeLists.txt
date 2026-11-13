# Copyright 2026 Tencent Inc.  All rights reserved.

file(GLOB_RECURSE QWEN4_EXP_PLE_SRCS *.cu)
list(FILTER QWEN4_EXP_PLE_SRCS EXCLUDE REGEX ".*test.cu")

add_library(llm_kernels_nvidia_kernel_sglang_qwen4_exp_ple STATIC ${QWEN4_EXP_PLE_SRCS})
set_property(TARGET llm_kernels_nvidia_kernel_sglang_qwen4_exp_ple PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET llm_kernels_nvidia_kernel_sglang_qwen4_exp_ple PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
target_include_directories(llm_kernels_nvidia_kernel_sglang_qwen4_exp_ple PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(llm_kernels_nvidia_kernel_sglang_qwen4_exp_ple PUBLIC -lcudart
    llm_kernels_nvidia_utils)

file(GLOB_RECURSE QWEN4_EXP_PLE_TEST_SRCS *test.cu)
if(QWEN4_EXP_PLE_TEST_SRCS)
  cc_test(llm_kernels_nvidia_kernel_sglang_qwen4_exp_ple_test
          SRCS ${QWEN4_EXP_PLE_TEST_SRCS}
          DEPS llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_sglang_qwen4_exp_ple)
endif()
