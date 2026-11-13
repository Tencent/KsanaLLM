# Copyright 2026 Tencent Inc.  All rights reserved.

file(GLOB_RECURSE QWEN4_EXP_HC_COMBINE_SRCS *.cu)
list(FILTER QWEN4_EXP_HC_COMBINE_SRCS EXCLUDE REGEX ".*test.cu")

add_library(llm_kernels_nvidia_kernel_sglang_qwen4_exp_hc_combine STATIC ${QWEN4_EXP_HC_COMBINE_SRCS})
set_property(TARGET llm_kernels_nvidia_kernel_sglang_qwen4_exp_hc_combine PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET llm_kernels_nvidia_kernel_sglang_qwen4_exp_hc_combine PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
target_include_directories(llm_kernels_nvidia_kernel_sglang_qwen4_exp_hc_combine PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(llm_kernels_nvidia_kernel_sglang_qwen4_exp_hc_combine PUBLIC -lcublas -lcudart -lcublasLt
    llm_kernels_nvidia_utils)

file(GLOB_RECURSE QWEN4_EXP_HC_COMBINE_TEST_SRCS *test.cu)
if(QWEN4_EXP_HC_COMBINE_TEST_SRCS)
  cc_test(llm_kernels_nvidia_kernel_sglang_qwen4_exp_hc_combine_test
          SRCS ${QWEN4_EXP_HC_COMBINE_TEST_SRCS}
          DEPS llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_sglang_qwen4_exp_hc_combine)
endif()
